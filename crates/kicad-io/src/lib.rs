//! KiCad 7–10 `.kicad_pcb` and `.kicad_sch` S-expression parser with KiCad 10
//! ZSTD+Base64 `embedded_files` decoding and schematic-to-PCB metadata merging.

pub mod embedded;
pub mod pcb_parser;
pub mod sch_parser;
pub mod sexpr;

#[cfg(test)]
mod tests;

pub use pcb_parser::{parse_kicad_pcb_file, parse_kicad_pcb_str};
pub use sch_parser::{
    LibSymbolMeta, SchematicDoc, SchematicSymbol, discover_and_load_schematics_for_pcb,
    merge_schematic_into_pcb, parse_kicad_sch_file, parse_kicad_sch_str,
};
pub use sexpr::{ParseError, SExpr, parse_sexpr};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum KicadIoError {
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    #[error("S-expression parse error: {0}")]
    Parse(#[from] ParseError),
    #[error("invalid KiCad file format: {0}")]
    InvalidFormat(String),
    #[error("operation cancelled by user")]
    Cancelled,
}

impl From<pcb_core::CancelledError> for KicadIoError {
    fn from(_: pcb_core::CancelledError) -> Self {
        KicadIoError::Cancelled
    }
}
