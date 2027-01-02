use crate::{
    auxiliary_client::AuxiliaryEngine,
    engine::{Cancellation, Password, PdfDocument, PdfError},
    pdfium_loader::sha256_reader,
    sandbox::{ChildJob, PortableContainer, interrupt_process, spawn_profile_args},
    transaction::{
        FileIdentity, discard_output, held_file_matches, identity_file, pin_output_directory,
        publish_pdf_validated,
    },
};
use std::{
    ffi::{OsStr, OsString},
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::windows::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

const LIMIT: u64 = 64 * 1024 * 1024;
const JSON_LIMIT: u64 = 16 * 1024 * 1024;
#[cfg(not(test))]
const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(45);
#[cfg(test)]
const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(1);
const RUNTIME: &[(&str, &str)] = &[
    (
        "qpdf.exe",
        "0e55f6c92032a4619b7018100142f930d8beaa37594527a09f9cc4875834e3de",
    ),
    (
        "qpdf30.dll",
        "9f23116d9369736490ae1aa8523935e1147ad80cff8b6e223fd86801af78b0ef",
    ),
    (
        "concrt140.dll",
        "8efda0374a4b4df975feeefbea3d86cafdd36802a0144c3d261295bd268071c7",
    ),
    (
        "msvcp140.dll",
        "59d325227321d52b9a523ea401ce6787a5d59f78229a0ff3a6f124e5d3445685",
    ),
    (
        "msvcp140_1.dll",
        "1c6522f4d005539109aa040f063659704bfda94a224142f50942573cfbcf7ec9",
    ),
    (
        "msvcp140_2.dll",
        "56318c983acc3914f8523be61f6b1f1c91e6c1ae4b6c531169882aa59baaec6b",
    ),
    (
        "msvcp140_atomic_wait.dll",
        "8b10c6bd4c3c427ce7c8be96ef0fef0f8187bc236962be62a03caef834b37dcd",
    ),
    (
        "msvcp140_codecvt_ids.dll",
        "695dbb4921cc1536429d238488cbee73581357a2fa05bb5c87b0f6ae48efcaca",
    ),
    (
        "vcruntime140.dll",
        "eb1ee979bf02324712346e5bdbfc59c785388bc50d18cc2688aae4b0734915a0",
    ),
    (
        "vcruntime140_1.dll",
        "a14b4a42a2c6df04d6d53a8340816023d953406f7f3d94996c7cab30c414ff63",
    ),
];

fn distribution_directory() -> Option<PathBuf> {
    if std::env::var_os("RSPDF_EXPERIMENTAL_QPDF").as_deref() == Some(OsStr::new("1")) {
        return Some(std::env::current_exe().ok()?.with_file_name("qpdf"));
    }
    std::env::var_os("RSPDF_EXPERIMENTAL_QPDF_BIN")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
}

pub fn enabled() -> bool {
    distribution_directory().is_some()
}

fn io_error(error: std::io::Error) -> PdfError {
    PdfError::Access(error.to_string())
}

fn invalid(message: &str) -> PdfError {
    PdfError::InvalidDocument(message.into())
}

fn pin(path: &Path) -> Result<File, PdfError> {
    let file = OpenOptions::new()
        .read(true)
        .share_mode(1)
        .custom_flags(0x0020_0000)
        .open(path)
        .map_err(io_error)?;
    let metadata = file.metadata().map_err(io_error)?;
    if !metadata.is_file()
        || metadata.file_attributes() & 0x400 != 0
        || !held_file_matches(&file, path)
    {
        return Err(invalid("File identity could not be secured"));
    }
    Ok(file)
}

fn available(directory: &Path) -> Result<u64, PdfError> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            path: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let path: Vec<u16> = directory.as_os_str().encode_wide().chain([0]).collect();
    let mut bytes = 0;
    // SAFETY: path is terminated and the only non-null out parameter is writable.
    if unsafe {
        GetDiskFreeSpaceExW(
            path.as_ptr(),
            &mut bytes,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(io_error(std::io::Error::last_os_error()));
    }
    Ok(bytes)
}

#[derive(Default)]
struct Artifacts(Vec<(PathBuf, FileIdentity)>);

impl Artifacts {
    fn create(&mut self, path: &Path) -> Result<File, PdfError> {
        let file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .access_mode(0xc001_0000)
            .share_mode(1)
            .open(path)
            .map_err(io_error)?;
        let Some(identity) = identity_file(&file) else {
            let _ = discard_output(&file);
            return Err(invalid("Could not identify the private artifact"));
        };
        self.0.push((path.to_owned(), identity));
        Ok(file)
    }
}

impl Drop for Artifacts {
    fn drop(&mut self) {
        for (path, expected) in &self.0 {
            if let Ok(file) = OpenOptions::new()
                .access_mode(0x8001_0000)
                .share_mode(1)
                .custom_flags(0x0020_0000)
                .open(path)
                && identity_file(&file).as_ref() == Some(expected)
            {
                let _ = discard_output(&file);
            }
        }
    }
}

fn copy_locked(
    mut source: &File,
    target: &Path,
    limit: u64,
    cancel: &Cancellation,
    artifacts: &mut Artifacts,
) -> Result<File, PdfError> {
    let size = source.metadata().map_err(io_error)?.len();
    if !(1..=limit).contains(&size) {
        return Err(invalid("Input exceeds the experimental size limit"));
    }
    let mut output = artifacts.create(target)?;
    let mut block = [0; 64 * 1024];
    let mut remaining = size;
    while remaining != 0 {
        cancel.check()?;
        let size = remaining.min(block.len() as u64) as usize;
        source.read_exact(&mut block[..size]).map_err(io_error)?;
        output.write_all(&block[..size]).map_err(io_error)?;
        remaining -= size as u64;
    }
    output.sync_all().map_err(io_error)?;
    drop(output);
    let mut imported = pin(target)?;
    source.seek(SeekFrom::Start(0)).map_err(io_error)?;
    let expected = sha256_reader(&mut source).map_err(PdfError::Access)?;
    if imported.metadata().map_err(io_error)?.len() != size
        || sha256_reader(&mut imported).map_err(PdfError::Access)? != expected
    {
        return Err(invalid("Private copy does not match the authorized input"));
    }
    imported.seek(SeekFrom::Start(0)).map_err(io_error)?;
    Ok(imported)
}

pub struct Protection {
    user: Password,
    owner: Password,
    pub copy: bool,
    pub print: bool,
    pub modify: bool,
}

impl Protection {
    pub fn new(
        user: Password,
        owner: Password,
        copy: bool,
        print: bool,
        modify: bool,
    ) -> Result<Self, PdfError> {
        let u = user.as_c_str().to_bytes();
        let o = owner.as_c_str().to_bytes();
        if u == o
            || [u, o]
                .iter()
                .any(|s| s.len() > 127 || s.iter().any(|&b| b < 32 || b == 127))
        {
            return Err(invalid(
                "Use distinct passwords of up to 127 UTF-8 bytes without control characters",
            ));
        }
        Ok(Self {
            user,
            owner,
            copy,
            print,
            modify,
        })
    }
}

fn run(
    exe: &Path,
    profile: &OsStr,
    args: &[&OsStr],
    limit: u64,
    cancel: &Cancellation,
    input: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<Vec<u8>, PdfError> {
    cancel.check()?;
    let mut child =
        spawn_profile_args(exe.as_os_str(), args, profile).map_err(PdfError::Backend)?;
    // SAFETY: the suspended child owns its process handle until this scope joins.
    let _job =
        unsafe { ChildJob::attach_process(child.raw_process()) }.map_err(PdfError::Backend)?;
    child.resume().map_err(PdfError::Backend)?;
    let handle = child.abort_handle();
    let (done, wait) = mpsc::channel();
    let timed_out = AtomicBool::new(false);
    let watchdog_timeout = &timed_out;
    let result = std::thread::scope(|scope| {
        scope.spawn(move || {
            let deadline = Instant::now() + WATCHDOG_TIMEOUT;
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                wait.recv_timeout(Duration::from_millis(30))
            {
                let expired = Instant::now() >= deadline;
                if cancel.check().is_err() || expired {
                    watchdog_timeout.store(expired, Ordering::Relaxed);
                    // SAFETY: child outlives this scoped watchdog.
                    unsafe { interrupt_process(handle) };
                    break;
                }
            }
        });
        let result = (|| {
            input(&mut child).map_err(io_error)?;
            child.close_input();
            let mut bytes = Vec::new();
            (&mut child)
                .take(limit + 1)
                .read_to_end(&mut bytes)
                .map_err(io_error)?;
            if bytes.len() as u64 > limit || !child.successful_exit() {
                crate::engine::clear_secret(&mut bytes);
                return Err(invalid(
                    "qpdf rejected the input, timed out, or exceeded its limit",
                ));
            }
            Ok(bytes)
        })();
        let _ = done.send(());
        result
    });
    if result.is_err() {
        child.terminate_and_wait();
    }
    cancel.check()?;
    if timed_out.load(Ordering::Relaxed) {
        return Err(PdfError::Backend("qpdf watchdog timed out".into()));
    }
    result
}

fn markers(mut source: &File) -> Result<(), PdfError> {
    source.seek(SeekFrom::Start(0)).map_err(io_error)?;
    let mut data = Vec::new();
    source
        .take(LIMIT + 1)
        .read_to_end(&mut data)
        .map_err(io_error)?;
    if data.len() as u64 > LIMIT
        || !data.starts_with(b"%PDF-")
        || data.windows(9).filter(|&part| part == b"startxref").count() != 1
        || data.windows(5).filter(|&part| part == b"%%EOF").count() != 1
        || !data.ends_with(b"%%EOF\n") && !data.ends_with(b"%%EOF\r\n")
    {
        return Err(invalid("Unsupported or ambiguous PDF revisions"));
    }
    Ok(())
}

fn without_signature(report: &[u8]) -> bool {
    // qpdf emits decoded PDF names in JSON. Reject ambiguous encodings of names
    // as well as the known signature, permission and cross-reference indicators.
    const BLOCKED: &[&[u8]] = &[
        b"/Sig",
        b"/DocTimeStamp",
        b"/ByteRange",
        b"/DocMDP",
        b"/FieldMDP",
        b"/Perms",
        b"/Encrypt",
        b"/Prev",
        b"/XRefStm",
    ];
    report.windows(7).any(|word| word == b"\"/Root\"")
        && !BLOCKED
            .iter()
            .any(|name| report.windows(name.len()).any(|word| word == *name))
        && !report
            .split(|&byte| byte == b'"')
            .any(|word| word.starts_with(b"/") && (word.contains(&b'#') || word.contains(&b'\\')))
}

fn json_value(report: &[u8], key: &[u8], expected: &[u8]) -> bool {
    report
        .windows(key.len())
        .position(|word| word == key)
        .is_some_and(|offset| {
            let mut tail = report[offset + key.len()..]
                .iter()
                .copied()
                .filter(|byte| !byte.is_ascii_whitespace());
            tail.next() == Some(b':') && tail.take(expected.len()).eq(expected.iter().copied())
        })
}

fn verify_encryption(
    exe: &Path,
    profile: &OsStr,
    path: &Path,
    protection: &Protection,
    cancel: &Cancellation,
) -> Result<(), PdfError> {
    let path = path
        .to_str()
        .ok_or_else(|| invalid("Unsupported validation path"))?;
    let mut report = run(
        exe,
        profile,
        &[OsStr::new("@-")],
        JSON_LIMIT,
        cancel,
        |pipe| {
            pipe.write_all(b"--password=")?;
            pipe.write_all(protection.owner.as_c_str().to_bytes())?;
            writeln!(pipe, "\n--json\n--json-key=encrypt\n{path}")
        },
    )?;
    let truth = |value| if value { &b"true"[..] } else { &b"false"[..] };
    let valid = json_value(&report, b"\"encrypted\"", b"true")
        && json_value(&report, b"\"ownerpasswordmatched\"", b"true")
        && json_value(&report, b"\"bits\"", b"256,")
        && json_value(&report, b"\"method\"", b"\"AESv3\"")
        && json_value(&report, b"\"streammethod\"", b"\"AESv3\"")
        && json_value(&report, b"\"stringmethod\"", b"\"AESv3\"")
        && json_value(&report, b"\"extract\"", truth(protection.copy))
        && json_value(&report, b"\"printhigh\"", truth(protection.print))
        && json_value(&report, b"\"modify\"", truth(protection.modify));
    crate::engine::clear_secret(&mut report);
    if valid {
        Ok(())
    } else {
        Err(invalid("AES-256 or document permissions did not match"))
    }
}

pub struct Prepared {
    bytes: Vec<u8>,
    original: PathBuf,
    source: File,
    _artifacts: Artifacts,
    validator: AuxiliaryEngine,
    protection: Option<Protection>,
    pub original_bytes: u64,
}

impl Prepared {
    pub fn bytes(&self) -> usize {
        self.bytes.len()
    }

    pub fn save(&mut self, destination: &Path, cancel: &Cancellation) -> Result<(), PdfError> {
        publish_pdf_validated(
            &self.bytes,
            destination,
            std::slice::from_ref(&self.original),
            cancel,
            |candidate| self.validate(candidate, cancel),
        )
    }

    fn validate(&self, candidate: &File, cancel: &Cancellation) -> Result<(), PdfError> {
        let mut source = self.validator.open_granted(&self.source, None, cancel)?;
        let count = source
            .page_count()
            .ok_or_else(|| invalid("Cannot determine source page count"))?;
        if count == 0 || count > 2048 {
            return Err(invalid("Unsupported page count"));
        }
        let original = (0..count)
            .map(|page| {
                let size = source.page_dimensions(page, cancel)?;
                Ok((
                    size.width_points,
                    size.height_points,
                    source.page_rotation(page, cancel)?,
                ))
            })
            .collect::<Result<Vec<_>, PdfError>>()?;
        let credentials = if let Some(protection) = &self.protection {
            let wrong = [
                c"RSPDF-invalid-validation-secret",
                c"RSPDF-invalid-2",
                c"RSPDF-invalid-3",
            ]
            .into_iter()
            .find(|&value| {
                value != protection.user.as_c_str() && value != protection.owner.as_c_str()
            })
            .expect("at most two credentials");
            if !matches!(
                self.validator.open_granted(candidate, None, cancel),
                Err(PdfError::PasswordProtected)
            ) || !matches!(
                self.validator.open_granted(candidate, Some(wrong), cancel),
                Err(PdfError::PasswordProtected)
            ) {
                return Err(invalid("The output did not require the expected password"));
            }
            [
                Some(protection.user.as_c_str()),
                Some(protection.owner.as_c_str()),
            ]
        } else {
            [None, None]
        };
        for password in credentials
            .into_iter()
            .take(if self.protection.is_some() { 2 } else { 1 })
        {
            let mut output = self.validator.open_granted(candidate, password, cancel)?;
            if output.page_count() != Some(count) {
                return Err(invalid("The output page count differs"));
            }
            for (page, expected) in (0..count).zip(&original) {
                cancel.check()?;
                let size = output.page_dimensions(page, cancel)?;
                if (
                    size.width_points,
                    size.height_points,
                    output.page_rotation(page, cancel)?,
                ) != *expected
                {
                    return Err(invalid("The output page geometry differs"));
                }
            }
        }
        Ok(())
    }
}

pub fn prepare(
    source_path: &Path,
    dll: &Path,
    protection: Option<Protection>,
    cancel: &Cancellation,
    progress: impl Fn(u8),
) -> Result<Prepared, PdfError> {
    let directory = distribution_directory().ok_or(PdfError::Unsupported)?;
    let original = std::path::absolute(source_path).map_err(io_error)?;
    let _original_pins = pin_output_directory(&original)?;
    let original_handle = pin(&original)?;
    let original_bytes = original_handle.metadata().map_err(io_error)?.len();
    if !(1..=LIMIT).contains(&original_bytes) {
        return Err(invalid("Source exceeds 64 MiB"));
    }
    let temp = std::env::temp_dir();
    let _scratch_pins = pin_output_directory(&temp.join("runtime"))?;
    if available(&temp)? < original_bytes + 2 * LIMIT + 64 * 1024 * 1024 {
        return Err(invalid("Insufficient free space for the private operation"));
    }
    let app = std::env::current_exe().map_err(io_error)?;
    let runtime = Arc::new(PortableContainer::provision(&app, dll).map_err(PdfError::Backend)?);
    let stage = runtime.exe.parent().expect("runtime directory");
    let source_path = stage.join("source.pdf");
    let _stage_pins = pin_output_directory(&source_path)?;
    let mut artifacts = Artifacts::default();
    let source = copy_locked(
        &original_handle,
        &source_path,
        LIMIT,
        cancel,
        &mut artifacts,
    )?;
    progress(1);
    let _distribution_pins = pin_output_directory(&directory.join("qpdf.exe"))?;
    let mut runtime_files = Vec::with_capacity(RUNTIME.len());
    for &(name, hash) in RUNTIME {
        let input = pin(&directory.join(name))?;
        let mut staged = copy_locked(
            &input,
            &stage.join(name),
            32 * 1024 * 1024,
            cancel,
            &mut artifacts,
        )?;
        let actual = sha256_reader(&mut staged).map_err(PdfError::Access)?;
        if !actual
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
            .eq_ignore_ascii_case(hash)
        {
            return Err(invalid(
                "The qpdf 12.4.4 runtime did not match the approved distribution",
            ));
        }
        runtime_files.push(staged);
    }
    markers(&source)?;
    let exe = stage.join("qpdf.exe");
    let report = run(
        &exe,
        &runtime.profile,
        &[
            OsStr::new("--json"),
            OsStr::new("--json-key=qpdf"),
            OsStr::new("--json-stream-data=none"),
            source_path.as_os_str(),
        ],
        JSON_LIMIT,
        cancel,
        |_| Ok(()),
    )?;
    if !without_signature(&report) || !held_file_matches(&source, &source_path) {
        return Err(invalid("Signed, ambiguous, or changed input refused"));
    }
    progress(2);
    let bytes = if let Some(protection) = &protection {
        let path = source_path
            .to_str()
            .ok_or_else(|| invalid("Unsupported staging path"))?;
        if path.contains(['\r', '\n']) {
            return Err(invalid("Unsupported staging path"));
        }
        run(
            &exe,
            &runtime.profile,
            &[OsStr::new("@-")],
            LIMIT,
            cancel,
            |pipe| {
                writeln!(pipe, "{path}\n--encrypt")?;
                pipe.write_all(b"--user-password=")?;
                pipe.write_all(protection.user.as_c_str().to_bytes())?;
                pipe.write_all(b"\n--owner-password=")?;
                pipe.write_all(protection.owner.as_c_str().to_bytes())?;
                writeln!(
                    pipe,
                    "\n--bits=256\n--extract={}\n--print={}\n--modify={}\n--\n-",
                    if protection.copy { "y" } else { "n" },
                    if protection.print { "full" } else { "none" },
                    if protection.modify { "all" } else { "none" }
                )
            },
        )?
    } else {
        let args: [OsString; 4] = [
            source_path.as_os_str().into(),
            "--object-streams=generate".into(),
            "--compress-streams=y".into(),
            "-".into(),
        ];
        run(
            &exe,
            &runtime.profile,
            &args.iter().map(OsString::as_os_str).collect::<Vec<_>>(),
            LIMIT,
            cancel,
            |_| Ok(()),
        )?
    };
    if !held_file_matches(&source, &source_path) {
        return Err(invalid("The private input identity changed"));
    }
    progress(3);
    let validator = AuxiliaryEngine::from_private_runtime(runtime.clone());
    let candidate_path = stage.join("validation.pdf");
    let mut candidate = artifacts.create(&candidate_path)?;
    candidate.write_all(&bytes).map_err(io_error)?;
    candidate.sync_all().map_err(io_error)?;
    drop(candidate);
    let mut candidate = pin(&candidate_path)?;
    if sha256_reader(&mut candidate).map_err(PdfError::Access)?
        != sha256_reader(&mut bytes.as_slice()).map_err(PdfError::Access)?
    {
        return Err(invalid("The validation copy differs from qpdf output"));
    }
    if let Some(protection) = &protection {
        verify_encryption(&exe, &runtime.profile, &candidate_path, protection, cancel)?;
    }
    drop(runtime_files);
    let result = Prepared {
        bytes,
        original,
        source,
        _artifacts: artifacts,
        validator,
        protection,
        original_bytes,
    };
    // The preview and final transaction are validated independently.
    let verdict = result.validate(&candidate, cancel);
    drop(candidate);
    verdict?;
    progress(4);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolated_stall_fixture() {
        if crate::sandbox::verify_container_token().is_ok() {
            std::thread::sleep(Duration::from_secs(15));
        }
    }

    #[test]
    fn watchdog_rejects_output_from_a_stalled_isolated_process() {
        let exe = std::env::current_exe().unwrap();
        let stage = PortableContainer::provision(&exe, &exe).unwrap();
        let result = run(
            &stage.exe,
            &stage.profile,
            &[
                OsStr::new("--exact"),
                OsStr::new("experimental_qpdf::tests::isolated_stall_fixture"),
            ],
            4096,
            &Cancellation::default(),
            |_| Ok(()),
        );
        assert!(
            matches!(result, Err(PdfError::Backend(message)) if message == "qpdf watchdog timed out")
        );
    }
}
