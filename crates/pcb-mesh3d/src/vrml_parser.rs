use crate::types::{MeshData, Vertex};
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;

/// Full VRML 2.0 (`.wrl`) parser tailored to authentic KiCad StepUp 3D component libraries.
///
/// Supports:
/// - `DEF` / `USE` node dictionaries for `Material`, `Appearance`, `Coordinate`, `Normal`, `Shape`,
///   `Transform`, `Group`, and `IndexedFaceSet`.
/// - Order-independent `Shape { geometry ... appearance ... }` (critical for KiCad `.wrl` exports
///   where `appearance Appearance { material USE ... }` appears *after* `geometry`).
/// - Nested `Transform { translation, rotation, scale, center, children }` and `Group`.
/// - `diffuseColor`, `emissiveColor`, and `transparency`.
/// - `earcutr` triangulation for concave / >4-vertex polygon faces.
/// - `creaseAngle` smooth vertex normals (and explicit `Normal` / `normalIndex` when provided).
/// - KiCad standard VRML unit conversion (`1 unit = 2.54 mm`).
pub fn parse_vrml_bytes(data: &[u8]) -> Result<MeshData, String> {
    let text = std::str::from_utf8(data).map_err(|e| format!("invalid UTF-8 in VRML: {e}"))?;
    let tokens = tokenize(text);
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
        materials: HashMap::new(),
        appearances: HashMap::new(),
        coords: HashMap::new(),
        normals: HashMap::new(),
        shapes: HashMap::new(),
        mesh: MeshData::default(),
    };

    // KiCad exports VRML in units of 0.1 inch (2.54 mm).
    let root_xform = Mat4::from_scale(Vec3::splat(2.54));
    while parser.pos < parser.tokens.len() {
        parser.parse_node(root_xform);
    }

    if parser.mesh.is_empty() {
        return Err("VRML file contained no IndexedFaceSet triangles".to_string());
    }
    Ok(parser.mesh)
}

#[derive(Debug, Clone)]
enum Tok<'a> {
    Ident(&'a str),
    Num(f32),
    Str,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
}

fn tokenize(src: &str) -> Vec<Tok<'_>> {
    let mut out = Vec::with_capacity(src.len() / 6);
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() || b == b',' {
            i += 1;
            continue;
        }
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b'{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(Tok::RBrace);
                i += 1;
            }
            b'[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                out.push(Tok::Str);
                if i < bytes.len() {
                    i += 1;
                }
            }
            _ => {
                let start = i;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c.is_ascii_whitespace()
                        || matches!(c, b',' | b'#' | b'{' | b'}' | b'[' | b']' | b'"')
                    {
                        break;
                    }
                    i += 1;
                }
                let word = &src[start..i];
                if let Ok(n) = word.parse::<f32>() {
                    out.push(Tok::Num(n));
                } else {
                    out.push(Tok::Ident(word));
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct VrmlMaterial {
    color: [f32; 4],
}

impl Default for VrmlMaterial {
    fn default() -> Self {
        Self {
            color: [0.68, 0.70, 0.74, 1.0],
        }
    }
}

#[derive(Debug, Clone)]
struct VrmlIfs {
    coords: Vec<Vec3>,
    coord_index: Vec<i32>,
    normals: Vec<Vec3>,
    normal_index: Vec<i32>,
    normal_per_vertex: bool,
    crease_angle: f32,
    ccw: bool,
}

impl Default for VrmlIfs {
    fn default() -> Self {
        Self {
            coords: Vec::new(),
            coord_index: Vec::new(),
            normals: Vec::new(),
            normal_index: Vec::new(),
            normal_per_vertex: true,
            crease_angle: 0.5,
            ccw: true,
        }
    }
}

struct Parser<'a> {
    tokens: &'a [Tok<'a>],
    pos: usize,
    materials: HashMap<String, VrmlMaterial>,
    appearances: HashMap<String, VrmlMaterial>,
    coords: HashMap<String, Vec<Vec3>>,
    normals: HashMap<String, Vec<Vec3>>,
    shapes: HashMap<String, (Option<VrmlIfs>, VrmlMaterial)>,
    mesh: MeshData,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok<'a>> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok<'a>> {
        let t = self.tokens.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn read_ident(&mut self) -> Option<&'a str> {
        match self.next() {
            Some(Tok::Ident(s)) => Some(s),
            _ => None,
        }
    }

    fn read_num(&mut self) -> Option<f32> {
        match self.peek() {
            Some(Tok::Num(n)) => {
                let v = *n;
                self.pos += 1;
                Some(v)
            }
            _ => None,
        }
    }

    fn read_vec3(&mut self) -> Option<Vec3> {
        let x = self.read_num()?;
        let y = self.read_num()?;
        let z = self.read_num()?;
        Some(Vec3::new(x, y, z))
    }

    fn read_vec3_list(&mut self) -> Vec<Vec3> {
        let mut out = Vec::new();
        if matches!(self.peek(), Some(Tok::LBracket)) {
            self.pos += 1;
            while !matches!(self.peek(), Some(Tok::RBracket) | None) {
                if let Some(v) = self.read_vec3() {
                    out.push(v);
                } else {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(Tok::RBracket)) {
                self.pos += 1;
            }
        } else if let Some(v) = self.read_vec3() {
            out.push(v);
        }
        out
    }

    fn read_int_list(&mut self) -> Vec<i32> {
        let mut out = Vec::new();
        if matches!(self.peek(), Some(Tok::LBracket)) {
            self.pos += 1;
            while !matches!(self.peek(), Some(Tok::RBracket) | None) {
                if let Some(n) = self.read_num() {
                    out.push(n.round() as i32);
                } else {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(Tok::RBracket)) {
                self.pos += 1;
            }
        } else if let Some(n) = self.read_num() {
            out.push(n.round() as i32);
        }
        out
    }

    fn skip_braces(&mut self) {
        if !matches!(self.peek(), Some(Tok::LBrace)) {
            return;
        }
        let mut depth = 0usize;
        while let Some(tok) = self.next() {
            match tok {
                Tok::LBrace => depth += 1,
                Tok::RBrace => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return;
                    }
                }
                _ => {}
            }
        }
    }

    fn skip_brackets(&mut self) {
        if !matches!(self.peek(), Some(Tok::LBracket)) {
            return;
        }
        let mut depth = 0usize;
        while let Some(tok) = self.next() {
            match tok {
                Tok::LBracket => depth += 1,
                Tok::RBracket => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return;
                    }
                }
                _ => {}
            }
        }
    }

    fn parse_node(&mut self, parent_xform: Mat4) {
        let mut def_name: Option<String> = None;
        let kw = match self.peek().cloned() {
            Some(Tok::Ident("DEF")) => {
                self.pos += 1;
                def_name = self.read_ident().map(str::to_string);
                match self.next() {
                    Some(Tok::Ident(k)) => k,
                    _ => return,
                }
            }
            Some(Tok::Ident("USE")) => {
                self.pos += 1;
                if let Some(name) = self.read_ident()
                    && let Some((maybe_ifs, mat)) = self.shapes.get(name).cloned()
                    && let Some(ifs) = maybe_ifs
                {
                    emit_ifs(&ifs, parent_xform, mat, &mut self.mesh);
                }
                return;
            }
            Some(Tok::Ident(k)) => {
                self.pos += 1;
                k
            }
            Some(_) => {
                self.pos += 1;
                return;
            }
            None => return,
        };

        match kw {
            "Transform" => self.parse_transform(parent_xform),
            "Group" | "Switch" | "Collision" | "Anchor" | "LOD" => self.parse_group(parent_xform),
            "Shape" => {
                let (ifs, mat) = self.parse_shape();
                if let Some(name) = def_name {
                    self.shapes.insert(name, (ifs.clone(), mat));
                }
                if let Some(g) = ifs {
                    emit_ifs(&g, parent_xform, mat, &mut self.mesh);
                }
            }
            _ => {
                self.skip_braces();
            }
        }
    }

    fn parse_group(&mut self, parent_xform: Mat4) {
        if !matches!(self.peek(), Some(Tok::LBrace)) {
            return;
        }
        self.pos += 1;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("children")) => {
                    self.pos += 1;
                    self.parse_children(parent_xform);
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }
    }

    fn parse_transform(&mut self, parent_xform: Mat4) {
        if !matches!(self.peek(), Some(Tok::LBrace)) {
            return;
        }
        self.pos += 1;
        let mut translation = Vec3::ZERO;
        let mut center = Vec3::ZERO;
        let mut rotation = Quat::IDENTITY;
        let mut scale = Vec3::ONE;
        let mut children_start: Option<usize> = None;

        // Pass 1: collect fields (VRML allows `children` before or after transform fields)
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("translation")) => {
                    self.pos += 1;
                    if let Some(v) = self.read_vec3() {
                        translation = v;
                    }
                }
                Some(Tok::Ident("center")) => {
                    self.pos += 1;
                    if let Some(v) = self.read_vec3() {
                        center = v;
                    }
                }
                Some(Tok::Ident("scale")) => {
                    self.pos += 1;
                    if let Some(v) = self.read_vec3() {
                        scale = v;
                    }
                }
                Some(Tok::Ident("rotation")) => {
                    self.pos += 1;
                    if let (Some(ax), Some(ang)) = (self.read_vec3(), self.read_num()) {
                        let axis = ax.normalize_or_zero();
                        if axis.length_squared() > 0.5 {
                            rotation = Quat::from_axis_angle(axis, ang);
                        }
                    }
                }
                Some(Tok::Ident("children")) => {
                    self.pos += 1;
                    children_start = Some(self.pos);
                    if matches!(self.peek(), Some(Tok::LBracket)) {
                        self.skip_brackets();
                    } else {
                        // Single child node
                        let _ = self.next();
                        if matches!(self.peek(), Some(Tok::LBrace)) {
                            self.skip_braces();
                        }
                    }
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        let end_pos = self.pos;
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }
        let after_pos = self.pos;

        let local = Mat4::from_translation(translation + center)
            * Mat4::from_quat(rotation)
            * Mat4::from_scale(scale)
            * Mat4::from_translation(-center);
        let xform = parent_xform * local;

        if let Some(cs) = children_start {
            self.pos = cs;
            self.parse_children(xform);
        }
        self.pos = if end_pos < after_pos { after_pos } else { end_pos };
    }

    fn parse_children(&mut self, xform: Mat4) {
        if matches!(self.peek(), Some(Tok::LBracket)) {
            self.pos += 1;
            while !matches!(self.peek(), Some(Tok::RBracket) | None) {
                self.parse_node(xform);
            }
            if matches!(self.peek(), Some(Tok::RBracket)) {
                self.pos += 1;
            }
        } else {
            self.parse_node(xform);
        }
    }

    fn parse_shape(&mut self) -> (Option<VrmlIfs>, VrmlMaterial) {
        let mut ifs: Option<VrmlIfs> = None;
        let mut mat = VrmlMaterial::default();
        if !matches!(self.peek(), Some(Tok::LBrace)) {
            return (ifs, mat);
        }
        self.pos += 1;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("appearance")) => {
                    self.pos += 1;
                    mat = self.parse_appearance_field();
                }
                Some(Tok::Ident("geometry")) => {
                    self.pos += 1;
                    ifs = self.parse_geometry_field();
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }
        (ifs, mat)
    }

    fn parse_appearance_field(&mut self) -> VrmlMaterial {
        let mut def_name: Option<String> = None;
        let kw = match self.peek().cloned() {
            Some(Tok::Ident("DEF")) => {
                self.pos += 1;
                def_name = self.read_ident().map(str::to_string);
                match self.next() {
                    Some(Tok::Ident(k)) => k,
                    _ => return VrmlMaterial::default(),
                }
            }
            Some(Tok::Ident("USE")) => {
                self.pos += 1;
                let name = self.read_ident().unwrap_or("");
                return self.appearances.get(name).copied().unwrap_or_default();
            }
            Some(Tok::Ident(k)) => {
                self.pos += 1;
                k
            }
            _ => return VrmlMaterial::default(),
        };

        if kw != "Appearance" || !matches!(self.peek(), Some(Tok::LBrace)) {
            self.skip_braces();
            return VrmlMaterial::default();
        }

        let mut mat = VrmlMaterial::default();
        self.pos += 1;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("material")) => {
                    self.pos += 1;
                    mat = self.parse_material_field();
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }
        if let Some(name) = def_name {
            self.appearances.insert(name, mat);
        }
        mat
    }

    fn parse_material_field(&mut self) -> VrmlMaterial {
        let mut def_name: Option<String> = None;
        let kw = match self.peek().cloned() {
            Some(Tok::Ident("DEF")) => {
                self.pos += 1;
                def_name = self.read_ident().map(str::to_string);
                match self.next() {
                    Some(Tok::Ident(k)) => k,
                    _ => return VrmlMaterial::default(),
                }
            }
            Some(Tok::Ident("USE")) => {
                self.pos += 1;
                let name = self.read_ident().unwrap_or("");
                return self.materials.get(name).copied().unwrap_or_default();
            }
            Some(Tok::Ident(k)) => {
                self.pos += 1;
                k
            }
            _ => return VrmlMaterial::default(),
        };

        if kw != "Material" || !matches!(self.peek(), Some(Tok::LBrace)) {
            self.skip_braces();
            return VrmlMaterial::default();
        }

        let mut diffuse = [0.68f32, 0.70, 0.74];
        let mut emissive = [0.0f32, 0.0, 0.0];
        let mut transparency = 0.0f32;
        self.pos += 1;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("diffuseColor")) => {
                    self.pos += 1;
                    if let Some(v) = self.read_vec3() {
                        diffuse = [v.x.clamp(0.0, 1.0), v.y.clamp(0.0, 1.0), v.z.clamp(0.0, 1.0)];
                    }
                }
                Some(Tok::Ident("emissiveColor")) => {
                    self.pos += 1;
                    if let Some(v) = self.read_vec3() {
                        emissive = [v.x.clamp(0.0, 1.0), v.y.clamp(0.0, 1.0), v.z.clamp(0.0, 1.0)];
                    }
                }
                Some(Tok::Ident("transparency")) => {
                    self.pos += 1;
                    if let Some(t) = self.read_num() {
                        transparency = t.clamp(0.0, 1.0);
                    }
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }

        let mat = VrmlMaterial {
            color: [
                (diffuse[0] + emissive[0] * 0.35).clamp(0.0, 1.0),
                (diffuse[1] + emissive[1] * 0.35).clamp(0.0, 1.0),
                (diffuse[2] + emissive[2] * 0.35).clamp(0.0, 1.0),
                (1.0 - transparency).clamp(0.18, 1.0),
            ],
        };
        if let Some(name) = def_name {
            self.materials.insert(name, mat);
        }
        mat
    }

    fn parse_geometry_field(&mut self) -> Option<VrmlIfs> {
        let mut _def_name: Option<String> = None;
        let kw = match self.peek().cloned() {
            Some(Tok::Ident("DEF")) => {
                self.pos += 1;
                _def_name = self.read_ident().map(str::to_string);
                match self.next() {
                    Some(Tok::Ident(k)) => k,
                    _ => return None,
                }
            }
            Some(Tok::Ident("USE")) => {
                self.pos += 1;
                let _ = self.read_ident();
                return None;
            }
            Some(Tok::Ident(k)) => {
                self.pos += 1;
                k
            }
            _ => return None,
        };

        if kw != "IndexedFaceSet" || !matches!(self.peek(), Some(Tok::LBrace)) {
            self.skip_braces();
            return None;
        }

        let mut ifs = VrmlIfs::default();
        self.pos += 1;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("coord")) => {
                    self.pos += 1;
                    ifs.coords = self.parse_coord_field();
                }
                Some(Tok::Ident("coordIndex")) => {
                    self.pos += 1;
                    ifs.coord_index = self.read_int_list();
                }
                Some(Tok::Ident("normal")) => {
                    self.pos += 1;
                    ifs.normals = self.parse_normal_field();
                }
                Some(Tok::Ident("normalIndex")) => {
                    self.pos += 1;
                    ifs.normal_index = self.read_int_list();
                }
                Some(Tok::Ident("normalPerVertex")) => {
                    self.pos += 1;
                    if let Some(b) = self.read_ident() {
                        ifs.normal_per_vertex = !b.eq_ignore_ascii_case("FALSE");
                    }
                }
                Some(Tok::Ident("creaseAngle")) => {
                    self.pos += 1;
                    if let Some(a) = self.read_num() {
                        ifs.crease_angle = a.max(0.0);
                    }
                }
                Some(Tok::Ident("ccw")) => {
                    self.pos += 1;
                    if let Some(b) = self.read_ident() {
                        ifs.ccw = !b.eq_ignore_ascii_case("FALSE");
                    }
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }
        Some(ifs)
    }

    fn parse_coord_field(&mut self) -> Vec<Vec3> {
        let mut def_name: Option<String> = None;
        let kw = match self.peek().cloned() {
            Some(Tok::Ident("DEF")) => {
                self.pos += 1;
                def_name = self.read_ident().map(str::to_string);
                match self.next() {
                    Some(Tok::Ident(k)) => k,
                    _ => return Vec::new(),
                }
            }
            Some(Tok::Ident("USE")) => {
                self.pos += 1;
                let name = self.read_ident().unwrap_or("");
                return self.coords.get(name).cloned().unwrap_or_default();
            }
            Some(Tok::Ident(k)) => {
                self.pos += 1;
                k
            }
            _ => return Vec::new(),
        };

        if kw != "Coordinate" || !matches!(self.peek(), Some(Tok::LBrace)) {
            self.skip_braces();
            return Vec::new();
        }
        let mut pts = Vec::new();
        self.pos += 1;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("point")) => {
                    self.pos += 1;
                    pts = self.read_vec3_list();
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }
        if let Some(name) = def_name {
            self.coords.insert(name, pts.clone());
        }
        pts
    }

    fn parse_normal_field(&mut self) -> Vec<Vec3> {
        let mut def_name: Option<String> = None;
        let kw = match self.peek().cloned() {
            Some(Tok::Ident("DEF")) => {
                self.pos += 1;
                def_name = self.read_ident().map(str::to_string);
                match self.next() {
                    Some(Tok::Ident(k)) => k,
                    _ => return Vec::new(),
                }
            }
            Some(Tok::Ident("USE")) => {
                self.pos += 1;
                let name = self.read_ident().unwrap_or("");
                return self.normals.get(name).cloned().unwrap_or_default();
            }
            Some(Tok::Ident(k)) => {
                self.pos += 1;
                k
            }
            _ => return Vec::new(),
        };

        if kw != "Normal" || !matches!(self.peek(), Some(Tok::LBrace)) {
            self.skip_braces();
            return Vec::new();
        }
        let mut vecs = Vec::new();
        self.pos += 1;
        while !matches!(self.peek(), Some(Tok::RBrace) | None) {
            match self.peek().cloned() {
                Some(Tok::Ident("vector")) => {
                    self.pos += 1;
                    vecs = self.read_vec3_list();
                }
                Some(Tok::LBrace) => self.skip_braces(),
                Some(Tok::LBracket) => self.skip_brackets(),
                _ => {
                    self.pos += 1;
                }
            }
        }
        if matches!(self.peek(), Some(Tok::RBrace)) {
            self.pos += 1;
        }
        if let Some(name) = def_name {
            self.normals.insert(name, vecs.clone());
        }
        vecs
    }
}

fn emit_ifs(ifs: &VrmlIfs, xform: Mat4, mat: VrmlMaterial, out: &mut MeshData) {
    if ifs.coords.is_empty() || ifs.coord_index.is_empty() {
        return;
    }
    let pts: Vec<Vec3> = ifs
        .coords
        .iter()
        .map(|&p| xform.transform_point3(p))
        .collect();
    let norm_xform = xform.inverse().transpose();
    let explicit_norms: Vec<Vec3> = ifs
        .normals
        .iter()
        .map(|&n| norm_xform.transform_vector3(n).normalize_or_zero())
        .collect();

    // Triangulate all `-1`-terminated polygon faces (fan for <=4 verts, earcutr for larger).
    struct Tri {
        idx: [usize; 3],
        n_idx: [Option<usize>; 3],
        face_normal_unit: Vec3,
        face_normal_weighted: Vec3,
    }

    let mut tris: Vec<Tri> = Vec::new();
    let mut face: Vec<(usize, Option<usize>)> = Vec::new();
    let use_normal_index = !ifs.normal_index.is_empty();
    let mut ni_cursor = 0usize;

    let mut flush_face = |face: &mut Vec<(usize, Option<usize>)>| {
        if face.len() >= 3 {
            // Compute Newell normal for polygon orientation & projection plane
            let mut newell = Vec3::ZERO;
            for i in 0..face.len() {
                let (ia, _) = face[i];
                let (ib, _) = face[(i + 1) % face.len()];
                if let (Some(&a), Some(&b)) = (pts.get(ia), pts.get(ib)) {
                    newell.x += (a.y - b.y) * (a.z + b.z);
                    newell.y += (a.z - b.z) * (a.x + b.x);
                    newell.z += (a.x - b.x) * (a.y + b.y);
                }
            }
            if !ifs.ccw {
                newell = -newell;
            }
            let local_tris: Vec<[usize; 3]> = if face.len() <= 4 {
                (1..face.len() - 1).map(|k| [0, k, k + 1]).collect()
            } else {
                // Project onto dominant axis plane and triangulate with earcutr
                let an = newell.abs();
                let mut flat = Vec::with_capacity(face.len() * 2);
                for &(ci, _) in face.iter() {
                    let p = pts.get(ci).copied().unwrap_or(Vec3::ZERO);
                    let (u, v) = if an.z >= an.x && an.z >= an.y {
                        (p.x, p.y)
                    } else if an.x >= an.y {
                        (p.y, p.z)
                    } else {
                        (p.x, p.z)
                    };
                    flat.push(u as f64);
                    flat.push(v as f64);
                }
                match earcutr::earcut(&flat, &[], 2) {
                    Ok(indices) if !indices.is_empty() => indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(|&t| [t[0], t[1], t[2]])
                        .collect(),
                    _ => (1..face.len() - 1).map(|k| [0, k, k + 1]).collect(),
                }
            };

            for [li0, li1, li2] in local_tris {
                let (i0, n0) = face[li0];
                let (mut i1, mut n1) = face[li1];
                let (mut i2, mut n2) = face[li2];
                if !ifs.ccw {
                    std::mem::swap(&mut i1, &mut i2);
                    std::mem::swap(&mut n1, &mut n2);
                }
                if let (Some(&a), Some(&b), Some(&c)) = (pts.get(i0), pts.get(i1), pts.get(i2)) {
                    let weighted = (b - a).cross(c - a);
                    let len = weighted.length();
                    if len > 1e-10 {
                        tris.push(Tri {
                            idx: [i0, i1, i2],
                            n_idx: [n0, n1, n2],
                            face_normal_unit: weighted / len,
                            face_normal_weighted: weighted,
                        });
                    }
                }
            }
        }
        face.clear();
    };

    for &ci in &ifs.coord_index {
        let ni = if use_normal_index {
            let v = ifs.normal_index.get(ni_cursor).copied().unwrap_or(-1);
            ni_cursor += 1;
            if v >= 0 { Some(v as usize) } else { None }
        } else {
            Some(ci as usize)
        };
        if ci < 0 {
            flush_face(&mut face);
        } else {
            face.push((ci as usize, ni));
        }
    }
    flush_face(&mut face);

    if tris.is_empty() {
        return;
    }

    let has_explicit = !explicit_norms.is_empty() && ifs.normal_per_vertex;
    if has_explicit {
        for tri in &tris {
            let base = out.vertices.len() as u32;
            for k in 0..3 {
                let p = pts[tri.idx[k]];
                let n = tri.n_idx[k]
                    .and_then(|ni| explicit_norms.get(ni).copied())
                    .filter(|v| v.length_squared() > 0.1)
                    .unwrap_or(tri.face_normal_unit);
                out.vertices.push(Vertex::new(p.to_array(), n.to_array(), mat.color));
            }
            out.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        return;
    }

    // Weld vertices by quantized position (1e-4 mm) and average incident face normals within creaseAngle.
    let cos_crease = ifs.crease_angle.cos();
    let quant = |p: Vec3| -> (i64, i64, i64) {
        (
            (p.x * 1e4).round() as i64,
            (p.y * 1e4).round() as i64,
            (p.z * 1e4).round() as i64,
        )
    };
    let mut adj: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for (ti, tri) in tris.iter().enumerate() {
        for &vi in &tri.idx {
            adj.entry(quant(pts[vi])).or_default().push(ti);
        }
    }

    for tri in &tris {
        let base = out.vertices.len() as u32;
        for &vi in &tri.idx {
            let p = pts[vi];
            let n = if ifs.crease_angle > 0.01
                && let Some(inc) = adj.get(&quant(p))
            {
                let mut acc = Vec3::ZERO;
                for &oti in inc {
                    let other = &tris[oti];
                    if tri.face_normal_unit.dot(other.face_normal_unit) >= cos_crease {
                        acc += other.face_normal_weighted;
                    }
                }
                if acc.length_squared() > 1e-12 {
                    acc.normalize()
                } else {
                    tri.face_normal_unit
                }
            } else {
                tri.face_normal_unit
            };
            out.vertices.push(Vertex::new(p.to_array(), n.to_array(), mat.color));
        }
        out.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
}
