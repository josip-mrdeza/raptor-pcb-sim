use crate::sexpr::SExpr;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use pcb_core::EmbeddedAsset;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;

/// Parses KiCad 9/10 `(embedded_files (file (name ...) (type ...) (data ...) [checksum|data_hash]))`.
///
/// Decodes Base64 payload and decompresses ZSTD frame (with graceful fallback to raw bytes
/// when an asset is stored uncompressed). Stores entries under both `kicad-embed://<name>`
/// and bare `<name>`.
pub fn parse_embedded_files(root: &SExpr, warnings: &mut Vec<String>) -> HashMap<String, EmbeddedAsset> {
    let mut assets = HashMap::new();

    for block in root.children_with_tag("embedded_files") {
        for file_node in block.children_with_tag("file") {
            let Some(name) = file_node.child_arg_text("name").map(str::to_string) else {
                continue;
            };
            let asset_type = file_node
                .child_arg_text("type")
                .unwrap_or("other")
                .to_string();

            // KiCad writes `(data ...)` either as a quoted string or multiple pipe-delimited/atom tokens.
            let raw_b64 = match file_node.find_child("data").and_then(SExpr::as_list) {
                Some(items) if items.len() >= 2 => {
                    let mut combined = String::new();
                    for item in &items[1..] {
                        if let Some(t) = item.as_text() {
                            combined.push_str(t.trim_matches('|'));
                        }
                    }
                    combined
                }
                _ => {
                    warnings.push(format!("Embedded file '{name}' missing (data ...) payload"));
                    continue;
                }
            };

            let cleaned: String = raw_b64.chars().filter(|c| !c.is_ascii_whitespace()).collect();
            let decoded = match STANDARD.decode(&cleaned) {
                Ok(b) => b,
                Err(e) => {
                    warnings.push(format!("Failed to Base64-decode embedded file '{name}': {e}"));
                    continue;
                }
            };

            // Decompress ZSTD if the magic frame header (0xFD2FB528 LE) is present.
            let bytes = if decoded.len() >= 4 && decoded[0..4] == [0x28, 0xB5, 0x2F, 0xFD] {
                match zstd::stream::read::Decoder::new(decoded.as_slice()) {
                    Ok(mut decoder) => {
                        let mut out = Vec::new();
                        match decoder.read_to_end(&mut out) {
                            Ok(_) => out,
                            Err(e) => {
                                warnings.push(format!(
                                    "Failed to ZSTD-decompress embedded file '{name}': {e}"
                                ));
                                continue;
                            }
                        }
                    }
                    Err(e) => {
                        warnings.push(format!(
                            "Invalid ZSTD header in embedded file '{name}': {e}"
                        ));
                        continue;
                    }
                }
            } else {
                decoded
            };

            // Optional SHA-256 checksum validation (KiCad 10 uses `checksum` for SHA-256).
            let mut checksum_ok = true;
            if let Some(expected) = file_node.child_arg_text("checksum") {
                let mut hasher = Sha256::new();
                hasher.update(&bytes);
                let digest = hasher.finalize();
                let hex = digest
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>();
                if !hex.eq_ignore_ascii_case(expected.trim()) {
                    checksum_ok = false;
                    warnings.push(format!(
                        "SHA-256 checksum mismatch for embedded file '{name}' (expected {expected}, got {hex})"
                    ));
                }
            }

            let asset = EmbeddedAsset {
                name: name.clone(),
                asset_type,
                bytes,
                checksum_ok,
            };
            assets.insert(format!("kicad-embed://{name}"), asset.clone());
            assets.insert(name, asset);
        }
    }

    assets
}
