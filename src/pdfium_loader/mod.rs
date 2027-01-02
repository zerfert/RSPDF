//! Platform boundary for the pinned PDFium library: integrity check, loading
//! and export lookup. Every platform pins one exact library by SHA-256.
#[cfg(target_os = "macos")]
mod macos;
#[cfg(windows)]
mod windows;

#[cfg(all(target_os = "macos", test))]
use macos::sha256_reader;
#[cfg(target_os = "macos")]
pub(crate) use macos::{Library, verify_library};
#[cfg(windows)]
pub(crate) use windows::{Library, sha256_reader, verify_library};

const MAX_LIBRARY_BYTES: u64 = 64 * 1024 * 1024;
const MIN_LIBRARY_BYTES: u64 = 1024;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    pub(crate) fn folder(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let folder = std::env::temp_dir().join(format!(
            "rspdf-pdfium-{name}-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&folder).expect("temporary folder");
        folder
    }

    #[test]
    fn sha256_reader_matches_known_vector() {
        let digest = sha256_reader(&mut &[][..]).expect("empty hash");
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(
            hex,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn sha256_reader_hashes_input_longer_than_one_chunk() {
        let data = vec![b'a'; 1_000_000];
        let digest = sha256_reader(&mut data.as_slice()).expect("long hash");
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(
            hex,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }
}
