//! 3D PCB board extrusion, 3-tier component assembly (embedded/external VRML/glTF/OBJ/STL,
//! parametric IPC-7351 procedural packages, courtyard proxy), and parallel BVH picking.

pub mod assembly;
pub mod board_builder;
pub mod picking;
pub mod procedural_ipc;
pub mod types;
pub mod vrml_parser;

#[cfg(test)]
mod tests;

pub use assembly::{AssemblyOptions, assemble_scene};
pub use board_builder::build_board_meshes;
pub use picking::{Aabb, BvhPicker, PickHit, ZonePickShape, point_in_polygon};
pub use procedural_ipc::generate_ipc_package_mesh;
pub use types::{AssembledScene, LayerMesh, MeshData, ModelInstance, Vertex};
pub use vrml_parser::parse_vrml_bytes;
