//! Verified Windows x64 update metadata and payloads. A provisioning build must
//! pin a production public key before any request can be made.
use crate::{engine::Cancellation, pdfium_loader::sha256_reader};
use semver::Version;
use serde::Deserialize;
use std::ffi::c_void;
use std::io::{Read, Write};
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};

pub const PRODUCTION_KEY: Option<[u8; 64]> = None;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Standalone,
    Packaged,
    Unknown,
}

fn package_channel(status: i32, length: u32) -> Channel {
    match status {
        15700 => Channel::Standalone,           // APPMODEL_ERROR_NO_PACKAGE
        122 if length > 1 => Channel::Packaged, // ERROR_INSUFFICIENT_BUFFER
        _ => Channel::Unknown,
    }
}

pub fn channel() -> Channel {
    static CHANNEL: std::sync::OnceLock<Channel> = std::sync::OnceLock::new();
    *CHANNEL.get_or_init(|| {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentPackageFullName(length: *mut u32, name: *mut u16) -> i32;
        }
        let mut length = 0;
        // SAFETY: a NULL buffer requests only the required length.
        let status = unsafe { GetCurrentPackageFullName(&mut length, null_mut()) };
        package_channel(status, length)
    })
}

pub fn enabled() -> bool {
    channel() == Channel::Standalone && PRODUCTION_KEY.is_some()
}

pub const MAX_INSTALLER: u64 = 128 * 1024 * 1024;
const MAX_MANIFEST: u64 = 32 * 1024;
const RELEASE_URL: &str = "https://github.com/zerfert/RSPDF/releases/download/";
const LATEST_URL: &str = "https://api.github.com/repos/zerfert/RSPDF/releases/latest";

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Disabled,
    Network,
    Cancelled,
    InvalidRelease,
    InvalidManifest,
    InvalidSignature,
    InvalidPayload,
    Storage,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u32,
    version: String,
    platform: String,
    architecture: String,
    installer: String,
    size: u64,
    sha256: String,
    url: String,
    notes: String,
}

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    prerelease: bool,
}

#[derive(Clone, Debug)]
pub struct VerifiedUpdate {
    version: Version,
    url: String,
    size: u64,
    digest: [u8; 32],
    notes: String,
}

impl VerifiedUpdate {
    pub fn version(&self) -> &Version {
        &self.version
    }
    pub fn notes(&self) -> &str {
        &self.notes
    }
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn verify_payload(&self, payload: &mut impl Read) -> Result<(), Error> {
        let mut bounded = payload.take(self.size + 1);
        let actual = sha256_reader(&mut bounded).map_err(|_| Error::InvalidPayload)?;
        if bounded.limit() != 1 || actual != self.digest {
            return Err(Error::InvalidPayload);
        }
        Ok(())
    }

    pub fn download(
        &self,
        output: impl Write,
        cancel: &Cancellation,
        progress: impl FnMut(u64),
    ) -> Result<(), Error> {
        if !enabled() {
            return Err(Error::Disabled);
        }
        if get(&self.url, self.size, output, cancel, progress)? != self.size {
            return Err(Error::InvalidPayload);
        }
        Ok(())
    }
}

fn verify_manifest(
    bytes: &[u8],
    signature: &[u8],
    key: &[u8; 64],
    version: &Version,
) -> Result<VerifiedUpdate, Error> {
    if bytes.len() as u64 > MAX_MANIFEST
        || signature.len() != 64
        || !verify_signature(bytes, signature, key)
    {
        return Err(Error::InvalidSignature);
    }
    let m: Manifest = serde_json::from_slice(bytes).map_err(|_| Error::InvalidManifest)?;
    let name = format!("RSPDF-{version}-Windows-x64-Setup.exe");
    let expected_url = format!("{RELEASE_URL}v{version}/{name}");
    if m.schema != 1
        || m.version != version.to_string()
        || m.platform != "windows"
        || m.architecture != "x64"
        || m.installer != name
        || m.url != expected_url
        || !(1..=MAX_INSTALLER).contains(&m.size)
        || m.notes.len() > 4000
        || m.sha256.len() != 64
        || !m.sha256.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return Err(Error::InvalidManifest);
    }
    let mut digest = [0; 32];
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&m.sha256[i * 2..i * 2 + 2], 16)
            .map_err(|_| Error::InvalidManifest)?;
    }
    Ok(VerifiedUpdate {
        version: version.clone(),
        url: m.url,
        size: m.size,
        digest,
        notes: m.notes,
    })
}

fn stable_version(release: Release, installed: &Version) -> Result<Option<Version>, Error> {
    if release.draft || release.prerelease {
        return Ok(None);
    }
    let tag = release
        .tag_name
        .strip_prefix('v')
        .ok_or(Error::InvalidRelease)?;
    let version = Version::parse(tag).map_err(|_| Error::InvalidRelease)?;
    if !version.pre.is_empty() || !version.build.is_empty() || version.to_string() != tag {
        return Err(Error::InvalidRelease);
    }
    Ok(version.cmp_precedence(installed).is_gt().then_some(version))
}

pub fn check(cancel: &Cancellation) -> Result<Option<VerifiedUpdate>, Error> {
    if channel() != Channel::Standalone {
        return Err(Error::Disabled);
    }
    let key = PRODUCTION_KEY.ok_or(Error::Disabled)?;
    let installed = Version::parse(env!("CARGO_PKG_VERSION")).map_err(|_| Error::InvalidRelease)?;
    check_release(&installed, &key, |url, limit| {
        let mut bytes = Vec::new();
        get(url, limit, &mut bytes, cancel, |_| {})?;
        Ok(bytes)
    })
}

fn check_release(
    installed: &Version,
    key: &[u8; 64],
    mut fetch: impl FnMut(&str, u64) -> Result<Vec<u8>, Error>,
) -> Result<Option<VerifiedUpdate>, Error> {
    let metadata = fetch(LATEST_URL, 1024 * 1024)?;
    let release = serde_json::from_slice(&metadata).map_err(|_| Error::InvalidRelease)?;
    let Some(version) = stable_version(release, installed)? else {
        return Ok(None);
    };
    let base = format!("{RELEASE_URL}v{version}/update-manifest");
    let manifest = fetch(&format!("{base}.json"), MAX_MANIFEST)?;
    let signature = fetch(&format!("{base}.sig"), 64)?;
    verify_manifest(&manifest, &signature, key, &version).map(Some)
}

type Handle = *mut c_void;

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptOpenAlgorithmProvider(
        out: *mut Handle,
        id: *const u16,
        provider: *const u16,
        flags: u32,
    ) -> i32;
    fn BCryptCloseAlgorithmProvider(algorithm: Handle, flags: u32) -> i32;
    fn BCryptImportKeyPair(
        algorithm: Handle,
        import: Handle,
        kind: *const u16,
        out: *mut Handle,
        bytes: *const u8,
        len: u32,
        flags: u32,
    ) -> i32;
    fn BCryptVerifySignature(
        key: Handle,
        padding: Handle,
        digest: *const u8,
        digest_len: u32,
        signature: *const u8,
        signature_len: u32,
        flags: u32,
    ) -> i32;
    fn BCryptDestroyKey(key: Handle) -> i32;
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn verify_signature(bytes: &[u8], signature: &[u8], public: &[u8; 64]) -> bool {
    let Ok(digest) = sha256_reader(&mut { bytes }) else {
        return false;
    };
    let mut blob = [0; 72];
    blob[..4].copy_from_slice(b"ECS1"); // BCRYPT_ECDSA_PUBLIC_P256_MAGIC
    blob[4..8].copy_from_slice(&32u32.to_le_bytes());
    blob[8..].copy_from_slice(public);
    // SAFETY: CNG imports the fixed-size public blob and verifies the SHA-256
    // digest against the 64-byte IEEE P1363 signature. All handles are released.
    unsafe {
        let mut algorithm = null_mut();
        if BCryptOpenAlgorithmProvider(&mut algorithm, wide("ECDSA_P256").as_ptr(), null(), 0) < 0 {
            return false;
        }
        let mut key = null_mut();
        let imported = BCryptImportKeyPair(
            algorithm,
            null_mut(),
            wide("ECCPUBLICBLOB").as_ptr(),
            &mut key,
            blob.as_ptr(),
            72,
            0,
        ) >= 0;
        let valid = imported
            && BCryptVerifySignature(
                key,
                null_mut(),
                digest.as_ptr(),
                32,
                signature.as_ptr(),
                signature.len() as u32,
                0,
            ) >= 0;
        if imported {
            BCryptDestroyKey(key);
        }
        BCryptCloseAlgorithmProvider(algorithm, 0);
        valid
    }
}

#[link(name = "winhttp")]
unsafe extern "system" {
    fn WinHttpOpen(
        agent: *const u16,
        access: u32,
        proxy: *const u16,
        bypass: *const u16,
        flags: u32,
    ) -> Handle;
    fn WinHttpConnect(session: Handle, server: *const u16, port: u16, reserved: u32) -> Handle;
    fn WinHttpOpenRequest(
        connection: Handle,
        verb: *const u16,
        object: *const u16,
        version: *const u16,
        referer: *const u16,
        accept: *const *const u16,
        flags: u32,
    ) -> Handle;
    fn WinHttpCloseHandle(handle: Handle) -> i32;
    fn WinHttpSetTimeouts(
        handle: Handle,
        resolve: i32,
        connect: i32,
        send: i32,
        receive: i32,
    ) -> i32;
    fn WinHttpSetOption(handle: Handle, option: u32, value: *const c_void, size: u32) -> i32;
    fn WinHttpSendRequest(
        handle: Handle,
        headers: *const u16,
        header_len: u32,
        optional: Handle,
        optional_len: u32,
        total: u32,
        context: usize,
    ) -> i32;
    fn WinHttpReceiveResponse(handle: Handle, reserved: Handle) -> i32;
    fn WinHttpQueryHeaders(
        handle: Handle,
        level: u32,
        name: *const u16,
        buffer: Handle,
        length: *mut u32,
        index: *mut u32,
    ) -> i32;
    fn WinHttpReadData(handle: Handle, buffer: Handle, count: u32, read: *mut u32) -> i32;
}

struct Http(Handle);
impl Http {
    fn new(handle: Handle) -> Result<Self, Error> {
        if handle.is_null() {
            Err(Error::Network)
        } else {
            Ok(Self(handle))
        }
    }
}
impl Drop for Http {
    fn drop(&mut self) {
        // SAFETY: this wrapper uniquely owns the WinHTTP handle.
        unsafe {
            WinHttpCloseHandle(self.0);
        }
    }
}

fn endpoint(url: &str, redirected: bool) -> Result<(&str, String), Error> {
    let (host, path) = url
        .strip_prefix("https://")
        .and_then(|s| s.split_once('/'))
        .ok_or(Error::InvalidManifest)?;
    let authorized = if redirected {
        host == "release-assets.githubusercontent.com"
            && path.starts_with("github-production-release-asset/")
    } else {
        url == LATEST_URL
            || (host == "github.com" && path.starts_with("zerfert/RSPDF/releases/download/"))
    };
    if !authorized
        || path.len() > 8192
        || !path
            .bytes()
            .all(|c| c.is_ascii_graphic() && c != 92 && c != b'#')
    {
        return Err(Error::InvalidManifest);
    }
    Ok((host, format!("/{path}")))
}

fn get(
    url: &str,
    limit: u64,
    mut output: impl Write,
    cancel: &Cancellation,
    mut progress: impl FnMut(u64),
) -> Result<u64, Error> {
    let check = || cancel.check().map_err(|_| Error::Cancelled);
    let deadline = Instant::now() + Duration::from_secs(120);
    check()?;
    // SAFETY: each WinHTTP handle is local, non-null and released in reverse
    // order. Arguments are owned buffers with lengths bounded above.
    unsafe {
        let session = Http::new(WinHttpOpen(wide("RSPDF").as_ptr(), 1, null(), null(), 0))?;
        if WinHttpSetTimeouts(session.0, 5000, 5000, 5000, 5000) == 0 {
            return Err(Error::Network);
        }
        let mut target = url.to_owned();
        for redirected in [false, true] {
            check()?;
            let (host, path) = endpoint(&target, redirected)?;
            let connection = Http::new(WinHttpConnect(session.0, wide(host).as_ptr(), 443, 0))?;
            let request = Http::new(WinHttpOpenRequest(
                connection.0,
                wide("GET").as_ptr(),
                wide(&path).as_ptr(),
                null(),
                null(),
                null(),
                0x0080_0000,
            ))?;
            let features: u32 = 1 | 2 | 4; // cookies, redirects and authentication
            if WinHttpSetOption(request.0, 63, (&raw const features).cast(), 4) == 0
                || WinHttpSendRequest(request.0, null(), 0, null_mut(), 0, 0, 0) == 0
                || WinHttpReceiveResponse(request.0, null_mut()) == 0
            {
                return Err(Error::Network);
            }
            check()?;
            let mut status = 0u32;
            let mut size = 4;
            if WinHttpQueryHeaders(
                request.0,
                19 | 0x2000_0000,
                null(),
                (&raw mut status).cast(),
                &mut size,
                null_mut(),
            ) == 0
            {
                return Err(Error::Network);
            }
            if status == 302 && !redirected && host == "github.com" {
                let mut location = [0u16; 8193];
                let mut len = (location.len() * 2) as u32;
                let mut index = 0;
                if WinHttpQueryHeaders(
                    request.0,
                    33,
                    null(),
                    location.as_mut_ptr().cast(),
                    &mut len,
                    &mut index,
                ) == 0
                    || len % 2 != 0
                {
                    return Err(Error::Network);
                }
                let used = (len / 2) as usize;
                target = String::from_utf16(location.get(..used).ok_or(Error::Network)?)
                    .map_err(|_| Error::Network)?;
                let mut len = (location.len() * 2) as u32;
                if WinHttpQueryHeaders(
                    request.0,
                    33,
                    null(),
                    location.as_mut_ptr().cast(),
                    &mut len,
                    &mut index,
                ) != 0
                    || std::io::Error::last_os_error().raw_os_error() != Some(12150)
                {
                    return Err(Error::Network);
                }
                continue;
            }
            if status != 200 {
                return Err(Error::Network);
            }
            let mut received = 0u64;
            let mut buffer = [0u8; 32768];
            loop {
                check()?;
                if Instant::now() >= deadline {
                    return Err(Error::Network);
                }
                let mut read = 0;
                if WinHttpReadData(
                    request.0,
                    buffer.as_mut_ptr().cast(),
                    buffer.len() as u32,
                    &mut read,
                ) == 0
                {
                    return Err(Error::Network);
                }
                check()?;
                if read == 0 {
                    return Ok(received);
                }
                received += u64::from(read);
                if received > limit {
                    return Err(Error::InvalidPayload);
                }
                output
                    .write_all(&buffer[..read as usize])
                    .map_err(|_| Error::Storage)?;
                progress(received);
            }
        }
    }
    Err(Error::Network)
}

use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

pub struct StagedInstaller {
    path: PathBuf,
    file: Option<File>,
    lease: Option<File>,
    _ancestors: Vec<File>,
    directory: File,
    launched: bool,
}

impl Drop for StagedInstaller {
    fn drop(&mut self) {
        self.file.take();
        if !self.launched && delete_stage_payload(&self.path) {
            let marker_removed = self
                .lease
                .take()
                .is_none_or(|lease| crate::transaction::discard_output(&lease).is_ok());
            if marker_removed {
                let _ = crate::transaction::discard_output(&self.directory);
            }
        }
    }
}

impl StagedInstaller {
    pub fn download(
        update: &VerifiedUpdate,
        cancel: &Cancellation,
        progress: impl FnMut(u64),
    ) -> Result<Self, Error> {
        if !enabled() {
            return Err(Error::Disabled);
        }
        let root = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or(Error::Storage)?);
        if !root.is_absolute() {
            return Err(Error::Storage);
        }
        let base = root.join(format!(
            "RSPDF-update-v1-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|_| Error::Storage)?
                .as_nanos()
        ));
        let ancestors =
            crate::transaction::pin_output_directory(&base).map_err(|_| Error::Storage)?;
        create_private_directory(&base)?;
        let directory = reclaim_directory_handle(&base).map_err(|_| Error::Storage)?;
        let name = format!("RSPDF-{}-Windows-x64-Setup.exe", update.version());
        let mut staged = Self {
            path: base.join(&name),
            file: None,
            lease: None,
            _ancestors: ancestors,
            directory,
            launched: false,
        };
        let mut lease = crate::transaction::reserve_output(&base.join(STAGING_LEASE))
            .map_err(|_| Error::Storage)?;
        let stored = lease
            .write_all(format!("{STAGING_MAGIC}{name}").as_bytes())
            .and_then(|()| lease.sync_all());
        staged.lease = Some(lease);
        stored.map_err(|_| Error::Storage)?;
        let mut writer = OpenOptions::new()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(&staged.path)
            .map_err(|_| Error::Storage)?;
        update.download(&mut writer, cancel, progress)?;
        writer.sync_all().map_err(|_| Error::Storage)?;
        drop(writer);
        let mut file = locked_installer(&staged.path)?;
        validate_installer(update, &mut file)?;
        verify_installer_version(&staged.path, update.version())?;
        let mut zone = staged.path.as_os_str().to_os_string();
        zone.push(":Zone.Identifier");
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(zone)
            .and_then(|mut stream| stream.write_all(b"[ZoneTransfer]\r\nZoneId=3\r\n"))
            .map_err(|_| Error::Storage)?;
        cancel.check().map_err(|_| Error::Cancelled)?;
        staged.file = Some(file);
        Ok(staged)
    }

    pub fn launch(mut self) -> Result<(), Error> {
        if !enabled() {
            return Err(Error::Disabled);
        }
        let current = locked_installer(&self.path)?;
        let before = self.file.as_ref().ok_or(Error::InvalidPayload)?;
        if crate::transaction::identity_file(&current).ok_or(Error::Storage)?
            != crate::transaction::identity_file(before).ok_or(Error::Storage)?
        {
            return Err(Error::InvalidPayload);
        }
        // Both read handles deny writes and deletion until CreateProcess maps the image.
        shell_install(&self.path)?;
        self.launched = true;
        Ok(())
    }
}

const STAGING_LEASE: &str = "rspdf-update.lease";
const STAGING_MAGIC: &str = "RSPDF-UPDATE-1\n";

fn is_staging_directory(name: &str) -> bool {
    name.strip_prefix("RSPDF-update-v1-")
        .and_then(|name| name.split_once('-'))
        .is_some_and(|(pid, nonce)| {
            !pid.is_empty()
                && pid.len() <= 10
                && !nonce.is_empty()
                && nonce.len() <= 39
                && pid
                    .bytes()
                    .chain(nonce.bytes())
                    .all(|byte| byte.is_ascii_digit())
        })
}

fn staging_payload(name: &str) -> bool {
    name.strip_prefix("RSPDF-")
        .and_then(|name| name.strip_suffix("-Windows-x64-Setup.exe"))
        .and_then(|version| Version::parse(version).ok())
        .is_some_and(|version| {
            version.pre.is_empty()
                && version.build.is_empty()
                && name == format!("RSPDF-{version}-Windows-x64-Setup.exe")
        })
}

pub fn recover_staging() {
    if channel() != Channel::Standalone {
        return;
    }
    let Some(root) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) else {
        return;
    };
    if !root.is_absolute() {
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries
        .flatten()
        .filter(|entry| entry.file_name().to_str().is_some_and(is_staging_directory))
        .take(32)
    {
        recover_directory(&entry.path());
    }
}

fn reclaim_handle(path: &Path) -> std::io::Result<File> {
    let file = OpenOptions::new()
        .access_mode(0x8001_0000) // GENERIC_READ | DELETE
        .share_mode(0)
        .custom_flags(0x0020_0000) // OPEN_REPARSE_POINT
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.file_attributes() & 0x400 != 0 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(file)
}

fn reclaim_directory_handle(path: &Path) -> std::io::Result<File> {
    let file = OpenOptions::new()
        .access_mode(0x0001_0080) // DELETE | FILE_READ_ATTRIBUTES
        .share_mode(3) // deny replacement while holding directory identity
        .custom_flags(0x0220_0000) // BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_dir() || metadata.file_attributes() & 0x400 != 0 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(file)
}

fn delete_stage_payload(path: &Path) -> bool {
    match reclaim_handle(path) {
        // Windows rejects deletion while Setup still maps the image.
        Ok(file) => crate::transaction::discard_output(&file).is_ok(),
        Err(error) => error.kind() == std::io::ErrorKind::NotFound,
    }
}

fn recover_directory(directory: &Path) {
    if !directory
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(is_staging_directory)
    {
        return;
    }
    let Ok(_ancestors) = crate::transaction::pin_output_directory(directory) else {
        return;
    };
    let Ok(owned_directory) = reclaim_directory_handle(directory) else {
        return;
    };
    let lease_path = directory.join(STAGING_LEASE);
    let Ok(mut lease) = reclaim_handle(&lease_path) else {
        return;
    };
    let mut marker = String::new();
    if (&mut lease).take(160).read_to_string(&mut marker).is_err() {
        return;
    }
    let payload = marker
        .strip_prefix(STAGING_MAGIC)
        .filter(|name| staging_payload(name));
    if payload.is_none() && !marker.is_empty() {
        return;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries {
        let Ok(entry) = entry else { return };
        let name = entry.file_name();
        if name != STAGING_LEASE && payload.is_none_or(|payload| name != payload) {
            return;
        }
    }
    if payload.is_some_and(|name| !delete_stage_payload(&directory.join(name))) {
        return;
    }
    if crate::transaction::discard_output(&lease).is_err() {
        return;
    }
    drop(lease);
    let _ = crate::transaction::discard_output(&owned_directory);
}

fn locked_installer(path: &Path) -> Result<File, Error> {
    let file = OpenOptions::new()
        .read(true)
        .share_mode(1)
        .custom_flags(0x0020_0000)
        .open(path)
        .map_err(|_| Error::Storage)?;
    let meta = file.metadata().map_err(|_| Error::Storage)?;
    if !meta.is_file() || meta.file_attributes() & 0x400 != 0 {
        return Err(Error::InvalidPayload);
    }
    Ok(file)
}

fn validate_installer(update: &VerifiedUpdate, file: &mut (impl Read + Seek)) -> Result<(), Error> {
    file.seek(SeekFrom::Start(0))
        .map_err(|_| Error::InvalidPayload)?;
    update.verify_payload(file)?;
    file.seek(SeekFrom::Start(0))
        .map_err(|_| Error::InvalidPayload)?;
    let mut dos = [0; 64];
    file.read_exact(&mut dos)
        .map_err(|_| Error::InvalidPayload)?;
    let offset = u64::from(u32::from_le_bytes(
        dos[60..64].try_into().expect("DOS field"),
    ));
    if &dos[..2] != b"MZ" || offset < 64 || offset + 26 > update.size {
        return Err(Error::InvalidPayload);
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|_| Error::InvalidPayload)?;
    let mut pe = [0; 26];
    file.read_exact(&mut pe)
        .map_err(|_| Error::InvalidPayload)?;
    if &pe[..6] != b"PE\0\0\x64\x86" || &pe[24..26] != b"\x0b\x02" || pe[23] & 0x20 != 0 {
        return Err(Error::InvalidPayload);
    }
    Ok(())
}

fn verify_installer_version(path: &Path, version: &Version) -> Result<(), Error> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: Handle, flags: u32) -> Handle;
        fn GetProcAddress(module: Handle, name: *const u8) -> *const c_void;
        fn FreeLibrary(module: Handle) -> i32;
    }
    type Size = unsafe extern "system" fn(*const u16, *mut u32) -> u32;
    type ReadVersion = unsafe extern "system" fn(*const u16, u32, u32, Handle) -> i32;
    type Query = unsafe extern "system" fn(*const c_void, *const u16, *mut Handle, *mut u32) -> i32;
    struct VersionLibrary(Handle);
    impl Drop for VersionLibrary {
        fn drop(&mut self) {
            // SAFETY: the wrapper owns this loaded module.
            unsafe {
                FreeLibrary(self.0);
            }
        }
    }
    let path: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    let (Ok(major), Ok(minor), Ok(patch)) = (
        u16::try_from(version.major),
        u16::try_from(version.minor),
        u16::try_from(version.patch),
    ) else {
        return Err(Error::InvalidPayload);
    };
    let wanted_ms = (u32::from(major) << 16) | u32::from(minor);
    let wanted_ls = u32::from(patch) << 16;
    // SAFETY: the installer is already locked by its caller. Win32 writes
    // into a bounded version resource buffer.
    unsafe {
        let module = LoadLibraryExW(wide("version.dll").as_ptr(), null_mut(), 0x800);
        if module.is_null() {
            return Err(Error::InvalidPayload);
        }
        let module = VersionLibrary(module);
        let size_fn = GetProcAddress(module.0, c"GetFileVersionInfoSizeW".as_ptr().cast());
        let read_fn = GetProcAddress(module.0, c"GetFileVersionInfoW".as_ptr().cast());
        let query_fn = GetProcAddress(module.0, c"VerQueryValueW".as_ptr().cast());
        if size_fn.is_null() || read_fn.is_null() || query_fn.is_null() {
            return Err(Error::InvalidPayload);
        }
        let get_size = std::mem::transmute::<*const c_void, Size>(size_fn);
        let read = std::mem::transmute::<*const c_void, ReadVersion>(read_fn);
        let query = std::mem::transmute::<*const c_void, Query>(query_fn);
        let size = get_size(path.as_ptr(), null_mut());
        if !(52..=65536).contains(&size) {
            return Err(Error::InvalidPayload);
        }
        let mut bytes = vec![0u8; size as usize];
        if read(path.as_ptr(), 0, size, bytes.as_mut_ptr().cast()) == 0 {
            return Err(Error::InvalidPayload);
        }
        let mut fixed = null_mut();
        let mut len = 0;
        if query(
            bytes.as_ptr().cast(),
            [92u16, 0].as_ptr(),
            &mut fixed,
            &mut len,
        ) == 0
            || len < 52
            || fixed.is_null()
        {
            return Err(Error::InvalidPayload);
        }
        let offset = (fixed as usize)
            .checked_sub(bytes.as_ptr() as usize)
            .ok_or(Error::InvalidPayload)?;
        let fixed = bytes
            .get(offset..offset + 52)
            .ok_or(Error::InvalidPayload)?;
        let field =
            |i| u32::from_le_bytes(fixed[i..i + 4].try_into().expect("fixed version field"));
        if field(0) != 0xfeef04bd
            || field(8) != wanted_ms
            || field(12) != wanted_ls
            || field(16) != wanted_ms
            || field(20) != wanted_ls
        {
            return Err(Error::InvalidPayload);
        }
    }
    Ok(())
}

fn create_private_directory(path: &Path) -> Result<(), Error> {
    use std::os::windows::ffi::OsStrExt;
    #[repr(C)]
    struct Attributes {
        size: u32,
        descriptor: Handle,
        inherit: i32,
    }
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            text: *const u16,
            revision: u32,
            output: *mut Handle,
            length: *mut u32,
        ) -> i32;
    }
    #[allow(clashing_extern_declarations)] // Same Win32 ABI as sandbox.rs.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateDirectoryW(path: *const u16, attributes: *const Attributes) -> i32;
        fn LocalFree(memory: Handle) -> Handle;
    }
    let path: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: the converted descriptor exists through CreateDirectory and is freed by LocalFree.
    unsafe {
        let mut descriptor = null_mut();
        if ConvertStringSecurityDescriptorToSecurityDescriptorW(
            wide("D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)").as_ptr(),
            1,
            &mut descriptor,
            null_mut(),
        ) == 0
        {
            return Err(Error::Storage);
        }
        let attributes = Attributes {
            size: std::mem::size_of::<Attributes>() as u32,
            descriptor,
            inherit: 0,
        };
        let result = CreateDirectoryW(path.as_ptr(), &attributes);
        LocalFree(descriptor);
        if result != 0 {
            Ok(())
        } else {
            Err(Error::Storage)
        }
    }
}

fn shell_install(path: &Path) -> Result<(), Error> {
    use std::os::windows::ffi::OsStrExt;
    #[repr(C)]
    struct Execute {
        size: u32,
        mask: u32,
        owner: Handle,
        verb: *const u16,
        file: *const u16,
        parameters: *const u16,
        directory: *const u16,
        show: i32,
        instance: Handle,
        id_list: Handle,
        class: *const u16,
        class_key: Handle,
        hot_key: u32,
        icon_or_monitor: Handle,
        process: Handle,
    }
    #[link(name = "shell32")]
    unsafe extern "system" {
        fn ShellExecuteExW(info: *mut Execute) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CloseHandle(handle: Handle) -> i32;
    }
    let parent: Vec<_> = path
        .parent()
        .ok_or(Error::Storage)?
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect();
    let path: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    let parameters = wide("/NOCLOSEAPPLICATIONS /NORESTARTAPPLICATIONS");
    let verb = wide("open");
    // SAFETY: all inactive pointer fields are NULL. The explicit path has
    // Mark-of-the-Web and no flags suppress zone checks or request elevation.
    unsafe {
        let mut info: Execute = std::mem::zeroed();
        info.size = std::mem::size_of::<Execute>() as u32;
        info.mask = 0x140; // SEE_MASK_NOASYNC | SEE_MASK_NOCLOSEPROCESS
        info.verb = verb.as_ptr();
        info.file = path.as_ptr();
        info.directory = parent.as_ptr();
        info.parameters = parameters.as_ptr();
        info.show = 1;
        let launched = ShellExecuteExW(&mut info) != 0 && !info.process.is_null();
        if !info.process.is_null() {
            CloseHandle(info.process);
        }
        launched.then_some(()).ok_or(Error::Storage)
    }
}

#[cfg(all(test, rspdf_updater_qa))]
#[path = "../tests/updater/unit.rs"]
mod tests;
