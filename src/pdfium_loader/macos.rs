//! PDFium dylib verification and loading on macOS arm64.
use super::{MAX_LIBRARY_BYTES, MIN_LIBRARY_BYTES};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::ptr::NonNull;

/// Pinned SHA-256 of the verified PDFium 161.0.8206 arm64 dylib. Signing the
/// dylib again changes this value.
const PDFIUM_SHA256: [u8; 32] = [
    0xab, 0x4c, 0x61, 0xce, 0x93, 0x1c, 0x79, 0x9d, 0x9c, 0x53, 0xe8, 0x8a, 0xb9, 0x50, 0xc5, 0xf3,
    0x24, 0xf7, 0x31, 0xa8, 0x9a, 0xbb, 0x6f, 0x65, 0xaa, 0x38, 0x49, 0x3c, 0x56, 0xe5, 0x44, 0x47,
];
const MH_MAGIC_64: u32 = 0xfeed_facf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const MH_DYLIB: u32 = 6;
const O_NOFOLLOW: i32 = 0x0100;
const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = 0x4;

/// `CC_SHA256_CTX` from CommonCrypto/CommonDigest.h.
#[repr(C)]
struct Sha256Context {
    count: [u32; 2],
    hash: [u32; 8],
    buffer: [u32; 16],
}

// All of these live in libSystem, which Rust already links on macOS.
unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
    fn CC_SHA256_Init(context: *mut Sha256Context) -> c_int;
    fn CC_SHA256_Update(context: *mut Sha256Context, data: *const c_void, len: u32) -> c_int;
    fn CC_SHA256_Final(digest: *mut u8, context: *mut Sha256Context) -> c_int;
}

/// Computes SHA-256 through CommonCrypto without custom cryptography.
pub(crate) fn sha256_reader(reader: &mut impl Read) -> Result<[u8; 32], String> {
    let mut context = Sha256Context {
        count: [0; 2],
        hash: [0; 8],
        buffer: [0; 16],
    };
    // SAFETY: context has the CC_SHA256_CTX layout. These calls always succeed.
    unsafe { CC_SHA256_Init(&mut context) };
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| format!("Cannot read PDFium library: {error}"))?;
        if read == 0 {
            break;
        }
        // SAFETY: buffer holds `read` initialized bytes, at most 64 KiB.
        unsafe { CC_SHA256_Update(&mut context, buffer.as_ptr().cast(), read as u32) };
    }
    let mut digest = [0u8; 32];
    // SAFETY: digest has the fixed 32-byte SHA-256 output length.
    unsafe { CC_SHA256_Final(digest.as_mut_ptr(), &mut context) };
    Ok(digest)
}

/// Verifies path shape, Mach-O arm64 header and pinned SHA-256 before loading.
///
/// macOS has no equivalent of the Windows share mode that blocks writers, so
/// the library must live in a directory other users cannot modify.
pub(crate) fn verify_library(path: &Path) -> Result<File, String> {
    if !path.is_absolute() {
        return Err("Expected a trusted local absolute PDFium library path".into());
    }
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                "PDFium library not found; install the verified arm64 dylib".into()
            } else {
                format!("Cannot access PDFium library: {error}")
            }
        })?;
    let metadata = file
        .metadata()
        .map_err(|error| format!("Cannot inspect PDFium library: {error}"))?;
    if !metadata.is_file() {
        return Err("PDFium library path is not a regular file".into());
    }
    if !(MIN_LIBRARY_BYTES..=MAX_LIBRARY_BYTES).contains(&metadata.len()) {
        return Err(format!(
            "PDFium library has unexpected size ({} bytes)",
            metadata.len()
        ));
    }
    // mach_header_64: magic, cputype, cpusubtype, filetype.
    let mut header = [0u8; 16];
    file.read_exact(&mut header)
        .map_err(|_| "PDFium library is truncated".to_string())?;
    let field = |index: usize| {
        u32::from_le_bytes([
            header[index * 4],
            header[index * 4 + 1],
            header[index * 4 + 2],
            header[index * 4 + 3],
        ])
    };
    if field(0) != MH_MAGIC_64 || field(1) != CPU_TYPE_ARM64 || field(3) != MH_DYLIB {
        return Err("PDFium library is not a compatible arm64 dylib".into());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|error| format!("Cannot read PDFium library: {error}"))?;
    crate::startup_trace::mark("pdfium_sha256_begin");
    let digest = sha256_reader(&mut file)?;
    crate::startup_trace::mark("pdfium_sha256_end");
    if digest != PDFIUM_SHA256 {
        return Err(
            "PDFium library failed the SHA-256 integrity check; use the verified 161.0.8206 arm64 build"
                .into(),
        );
    }
    Ok(file)
}

pub(crate) struct Library(NonNull<c_void>);

impl Library {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        if !path.is_absolute() {
            return Err("Expected a trusted local absolute PDFium library path".into());
        }
        let name = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "Invalid PDFium library path".to_string())?;
        // SAFETY: name is NUL-terminated. An absolute path skips the search
        // paths, and RTLD_LOCAL keeps the exports out of the global namespace.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        NonNull::new(handle).map(Self).ok_or_else(|| {
            // SAFETY: dlerror returns null or a string valid until the next
            // dl call on this thread; it is copied immediately.
            let detail = unsafe {
                let error = dlerror();
                if error.is_null() {
                    "unknown error".into()
                } else {
                    CStr::from_ptr(error).to_string_lossy().into_owned()
                }
            };
            format!("Cannot load PDFium: {detail}")
        })
    }

    /// Returns the address of an export, or null when it is missing.
    pub(crate) fn symbol(&self, name: &CStr) -> *const c_void {
        // SAFETY: the library is loaded and name is NUL-terminated.
        unsafe { dlsym(self.0.as_ptr(), name.as_ptr()) }
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: all borrowed entry points have completed before unloading.
        unsafe { dlclose(self.0.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdfium_loader::tests::folder;

    #[test]
    fn rejects_missing_incompatible_and_wrong_hash_dylibs() {
        let folder = folder("verify");
        let error = verify_library(&folder.join("missing.dylib")).unwrap_err();
        assert!(error.contains("not found"), "{error}");
        let error = verify_library(Path::new("libpdfium.dylib")).unwrap_err();
        assert!(error.contains("absolute"), "{error}");

        let path = folder.join("libpdfium.dylib");
        std::fs::write(&path, b"tiny").unwrap();
        let error = verify_library(&path).unwrap_err();
        assert!(error.contains("unexpected size"), "{error}");

        let mut image = vec![0u8; 4096];
        image[0..4].copy_from_slice(&MH_MAGIC_64.to_le_bytes());
        image[4..8].copy_from_slice(&0x0100_0007u32.to_le_bytes());
        image[12..16].copy_from_slice(&MH_DYLIB.to_le_bytes());
        std::fs::write(&path, &image).unwrap();
        let error = verify_library(&path).unwrap_err();
        assert!(error.contains("arm64"), "{error}");

        image[4..8].copy_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        std::fs::write(&path, &image).unwrap();
        let error = verify_library(&path).unwrap_err();
        assert!(error.contains("SHA-256"), "{error}");

        let link = folder.join("link.dylib");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        let error = verify_library(&link).unwrap_err();
        assert!(error.contains("Cannot access"), "{error}");

        std::fs::remove_dir_all(folder).unwrap();
    }
}
