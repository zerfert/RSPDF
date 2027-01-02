//! PDFium DLL verification and loading on Windows x64.
use super::{MAX_LIBRARY_BYTES, MIN_LIBRARY_BYTES};
use std::ffi::{CStr, c_void};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{NonNull, null, null_mut};

const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
/// Pinned SHA-256 of the verified PDFium 161.0.8206 x64 DLL.
const PDFIUM_SHA256: [u8; 32] = [
    0x6c, 0xf5, 0x59, 0xf7, 0xcf, 0xc9, 0xb7, 0x80, 0x80, 0x2a, 0x24, 0x16, 0x49, 0x4b, 0x3b, 0x30,
    0x43, 0xf6, 0x7b, 0xe8, 0xe0, 0x9b, 0x08, 0x03, 0x7a, 0x3b, 0x35, 0xe6, 0xa7, 0x00, 0x2f, 0x8b,
];
const PE_MACHINE_AMD64: u16 = 0x8664;

type Handle = *mut c_void;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: Handle, flags: u32) -> Handle;
    fn GetProcAddress(module: Handle, name: *const u8) -> *const c_void;
    fn FreeLibrary(module: Handle) -> i32;
}

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptOpenAlgorithmProvider(
        algorithm: *mut Handle,
        identifier: *const u16,
        implementation: *const u16,
        flags: u32,
    ) -> i32;
    fn BCryptGetProperty(
        object: Handle,
        property: *const u16,
        output: *mut u8,
        output_len: u32,
        result: *mut u32,
        flags: u32,
    ) -> i32;
    fn BCryptCreateHash(
        algorithm: Handle,
        hash: *mut Handle,
        object: *mut u8,
        object_len: u32,
        secret: *const u8,
        secret_len: u32,
        flags: u32,
    ) -> i32;
    fn BCryptHashData(hash: Handle, input: *mut u8, input_len: u32, flags: u32) -> i32;
    fn BCryptFinishHash(hash: Handle, output: *mut u8, output_len: u32, flags: u32) -> i32;
    fn BCryptDestroyHash(hash: Handle) -> i32;
    fn BCryptCloseAlgorithmProvider(algorithm: Handle, flags: u32) -> i32;
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

struct Algorithm(Handle);

impl Drop for Algorithm {
    fn drop(&mut self) {
        // SAFETY: this handle came from BCryptOpenAlgorithmProvider.
        unsafe {
            BCryptCloseAlgorithmProvider(self.0, 0);
        }
    }
}

struct Hash(Handle);

impl Drop for Hash {
    fn drop(&mut self) {
        // SAFETY: this handle came from BCryptCreateHash.
        unsafe {
            BCryptDestroyHash(self.0);
        }
    }
}

/// Computes SHA-256 through Windows CNG without custom cryptography.
pub(crate) fn sha256_reader(reader: &mut impl Read) -> Result<[u8; 32], String> {
    let identifier = wide("SHA256");
    let mut provider: Handle = null_mut();
    // SAFETY: identifier is NUL-terminated UTF-16 and provider is a valid out pointer.
    let status =
        unsafe { BCryptOpenAlgorithmProvider(&mut provider, identifier.as_ptr(), null(), 0) };
    if status < 0 {
        return Err(format!(
            "Cannot open SHA-256 provider: 0x{:08X}",
            status as u32
        ));
    }
    let provider = Algorithm(provider);
    let property = wide("ObjectLength");
    let mut object_len = 0u32;
    let mut result = 0u32;
    // SAFETY: the output buffer matches its declared u32 length.
    let status = unsafe {
        BCryptGetProperty(
            provider.0,
            property.as_ptr(),
            (&mut object_len as *mut u32).cast(),
            4,
            &mut result,
            0,
        )
    };
    if status < 0 || result != 4 || object_len == 0 || object_len > 64 * 1024 {
        return Err(format!(
            "Cannot query SHA-256 provider: 0x{:08X}",
            status as u32
        ));
    }
    let mut object = vec![0u8; object_len as usize];
    let mut raw_hash: Handle = null_mut();
    // SAFETY: object provides object_len writable bytes for the hash object.
    let status = unsafe {
        BCryptCreateHash(
            provider.0,
            &mut raw_hash,
            object.as_mut_ptr(),
            object_len,
            null(),
            0,
            0,
        )
    };
    if status < 0 {
        return Err(format!(
            "Cannot create SHA-256 hash: 0x{:08X}",
            status as u32
        ));
    }
    let hash = Hash(raw_hash);
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("Cannot read PDFium DLL: {error}"))?;
        if read == 0 {
            break;
        }
        let length = u32::try_from(read).map_err(|_| "Invalid hash chunk size".to_string())?;
        // SAFETY: buffer holds at least `read` initialized bytes.
        let status = unsafe { BCryptHashData(hash.0, buffer.as_mut_ptr(), length, 0) };
        if status < 0 {
            return Err(format!("Cannot hash PDFium DLL: 0x{:08X}", status as u32));
        }
    }
    let mut digest = [0u8; 32];
    // SAFETY: digest has the fixed 32-byte SHA-256 output length.
    let status = unsafe { BCryptFinishHash(hash.0, digest.as_mut_ptr(), 32, 0) };
    if status < 0 {
        return Err(format!(
            "Cannot finish SHA-256 hash: 0x{:08X}",
            status as u32
        ));
    }
    Ok(digest)
}

/// Verifies path shape, PE x64 header and pinned SHA-256 before loading the DLL.
pub(crate) fn verify_library(path: &Path) -> Result<File, String> {
    if !path.is_absolute() || path.as_os_str().to_string_lossy().starts_with(r"\\") {
        return Err("Expected a trusted local absolute PDFium DLL path".into());
    }
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(1) // FILE_SHARE_READ, never WRITE or DELETE
        .custom_flags(0x0020_0000) // FILE_FLAG_OPEN_REPARSE_POINT
        .open(path)
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                "PDFium DLL not found; place the verified x64 DLL next to rspdf.exe".into()
            } else {
                format!("Cannot access PDFium DLL: {error}")
            }
        })?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("Cannot inspect PDFium DLL: {error}"))?;
    if !metadata.is_file() || metadata.file_attributes() & 0x400 != 0 {
        return Err("PDFium DLL path is not a regular file".into());
    }
    if !(MIN_LIBRARY_BYTES..=MAX_LIBRARY_BYTES).contains(&metadata.len()) {
        return Err(format!(
            "PDFium DLL has unexpected size ({} bytes)",
            metadata.len()
        ));
    }
    let mut dos = [0u8; 64];
    file.read_exact(&mut dos)
        .map_err(|_| "PDFium DLL is truncated".to_string())?;
    if &dos[0..2] != b"MZ" {
        return Err("PDFium DLL is not a valid 64-bit Windows library".into());
    }
    let pe_offset = u64::from(u32::from_le_bytes([
        dos[0x3c], dos[0x3d], dos[0x3e], dos[0x3f],
    ]));
    if pe_offset
        .checked_add(6)
        .is_none_or(|end| end > metadata.len())
    {
        return Err("PDFium DLL is not a valid 64-bit Windows library".into());
    }
    file.seek(SeekFrom::Start(pe_offset))
        .map_err(|error| format!("Cannot read PDFium DLL: {error}"))?;
    let mut header = [0u8; 6];
    file.read_exact(&mut header)
        .map_err(|_| "PDFium DLL is truncated".to_string())?;
    if &header[0..4] != b"PE\0\0" || u16::from_le_bytes([header[4], header[5]]) != PE_MACHINE_AMD64
    {
        return Err("PDFium DLL is not a compatible 64-bit (x64) library".into());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| format!("Cannot read PDFium DLL: {error}"))?;
    crate::startup_trace::mark("pdfium_sha256_begin");
    let digest = sha256_reader(&mut file)?;
    crate::startup_trace::mark("pdfium_sha256_end");
    if digest != PDFIUM_SHA256 {
        return Err(
            "PDFium DLL failed the SHA-256 integrity check; use the verified 161.0.8206 x64 build"
                .into(),
        );
    }
    Ok(file)
}

pub(crate) struct Library(NonNull<c_void>);

impl Library {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        if !path.is_absolute() || path.as_os_str().to_string_lossy().starts_with(r"\\") {
            return Err("Expected a trusted local absolute PDFium DLL path".into());
        }
        let mut wide = path.as_os_str().encode_wide().collect::<Vec<_>>();
        if wide.contains(&0) {
            return Err("Invalid PDFium DLL path".into());
        }
        wide.push(0);
        // SAFETY: the path is NUL-terminated. Search dependencies in the
        // explicit DLL directory and System32 only.
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        NonNull::new(module)
            .map(Self)
            .ok_or_else(|| format!("Cannot load PDFium: {}", std::io::Error::last_os_error()))
    }

    /// Returns the address of an export, or null when it is missing.
    pub(crate) fn symbol(&self, name: &CStr) -> *const c_void {
        // SAFETY: the module is loaded and name is NUL-terminated.
        unsafe { GetProcAddress(self.0.as_ptr(), name.as_ptr().cast()) }
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: all borrowed entry points have completed before unloading.
        unsafe { FreeLibrary(self.0.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdfium_loader::tests::folder;

    #[test]
    fn rejects_missing_incompatible_and_wrong_hash_dlls() {
        let folder = folder("verify");
        let missing = folder.join("missing.dll");
        let error = verify_library(&missing).unwrap_err();
        assert!(error.contains("not found"), "{error}");

        assert!(
            verify_library(Path::new("pdfium.dll"))
                .unwrap_err()
                .contains("absolute")
        );

        let text = folder.join("text.dll");
        std::fs::write(&text, vec![b'x'; 4096]).unwrap();
        let error = verify_library(&text).unwrap_err();
        assert!(error.contains("64-bit"), "{error}");

        let mut pe = vec![0u8; 4096];
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        pe[0x40..0x44].copy_from_slice(b"PE\0\0");
        pe[0x44..0x46].copy_from_slice(&0x014cu16.to_le_bytes());
        let x86 = folder.join("x86.dll");
        std::fs::write(&x86, &pe).unwrap();
        let error = verify_library(&x86).unwrap_err();
        assert!(error.contains("64-bit"), "{error}");

        pe[0x44..0x46].copy_from_slice(&PE_MACHINE_AMD64.to_le_bytes());
        let fake = folder.join("fake-x64.dll");
        std::fs::write(&fake, &pe).unwrap();
        let error = verify_library(&fake).unwrap_err();
        assert!(error.contains("SHA-256"), "{error}");

        let tiny = folder.join("tiny.dll");
        std::fs::write(&tiny, b"MZ").unwrap();
        let error = verify_library(&tiny).unwrap_err();
        assert!(error.contains("unexpected size"), "{error}");

        pe[0x3c..0x40].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&fake, &pe).unwrap();
        let error = verify_library(&fake).unwrap_err();
        assert!(error.contains("64-bit"), "{error}");

        std::fs::remove_dir_all(folder).unwrap();
    }
}
