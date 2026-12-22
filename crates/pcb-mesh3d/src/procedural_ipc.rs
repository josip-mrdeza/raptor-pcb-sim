use crate::types::MeshData;
use pcb_core::{Footprint, ModelSource};

/// Generates a realistic parametric IPC-7351 3D package mesh (origin on board mounting surface, Z-up).
/// Guarantees every PCB footprint has a solid assembled 3D body even without external STEP libraries.
pub fn generate_ipc_package_mesh(fp: &Footprint) -> (MeshData, ModelSource) {
    let lib = fp.library_id.to_ascii_uppercase();
    let ref_pfx = fp
        .reference
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect::<String>()
        .to_ascii_uppercase();

    let (w, d) = footprint_span_mm(fp);
    let mut mesh = MeshData::default();

    // Mounting holes need no solid 3D body
    if lib.contains("MOUNTINGHOLE") || ref_pfx == "H" {
        // Add subtle thin metallic ring marker
        mesh.push_cylinder(0.0, 0.0, 0.0, 0.12, (w * 0.5).max(1.6), 18, [0.55, 0.58, 0.64, 0.85]);
        return (mesh, ModelSource::ProceduralIpc);
    }

    let epoxy_dark = [0.14, 0.14, 0.16, 1.0];
    let metal_lead = [0.78, 0.80, 0.84, 1.0];
    let metal_tab = [0.74, 0.76, 0.80, 1.0];
    let pin1_dot = [0.85, 0.82, 0.94, 1.0];

    if lib.contains("TERMINALBLOCK") || (ref_pfx == "J" && w >= 4.0) {
        // Green/slate Phoenix-style screw terminal block with brass screw heads
        let housing = [0.16, 0.42, 0.28, 1.0];
        let bw = w.max(6.0);
        let bd = d.max(9.0);
        mesh.push_box([-bw * 0.48, -bd * 0.48, 0.0], [bw * 0.48, bd * 0.48, 8.5], housing);
        mesh.push_box([-bw * 0.42, -bd * 0.44, 8.5], [bw * 0.42, bd * 0.44, 9.6], [0.12, 0.34, 0.22, 1.0]);
        for s in [-2.54f32, 2.54] {
            if s.abs() < bd * 0.45 {
                mesh.push_cylinder(0.0, s, 8.4, 9.8, 1.35, 14, metal_lead);
                mesh.push_box([-1.1, s - 0.22, 9.75], [1.1, s + 0.22, 9.9], [0.22, 0.24, 0.26, 1.0]);
            }
        }
        return (mesh, ModelSource::ProceduralIpc);
    }

    if lib.contains("CP_ELEC") || (ref_pfx == "C" && w >= 6.0) {
        // Aluminum SMD electrolytic can on chamfered black base
        let base_s = w.max(d).max(6.0) * 0.48;
        let can_r = base_s * 0.88;
        let h = (w.max(d) * 0.9).clamp(5.0, 11.0);
        mesh.push_box([-base_s, -base_s, 0.0], [base_s, base_s, 0.9], epoxy_dark);
        mesh.push_cylinder(0.0, 0.0, 0.9, h, can_r, 20, [0.80, 0.82, 0.86, 1.0]);
        // Polarity stripe
        mesh.push_box([-can_r * 0.92, -can_r * 0.28, h - 0.02], [-can_r * 0.3, can_r * 0.28, h + 0.08], [0.14, 0.14, 0.18, 1.0]);
        return (mesh, ModelSource::ProceduralIpc);
    }

    if lib.contains("INDUCTOR") || ref_pfx == "L" {
        // Molded shielded power inductor
        let bw = w.max(4.0) * 0.46;
        let bd = d.max(4.0) * 0.46;
        let h = (w.max(d) * 0.52).clamp(2.2, 7.5);
        mesh.push_box([-bw, -bd, 0.2], [bw, bd, h], [0.22, 0.22, 0.25, 1.0]);
        // Metallic side terminations
        mesh.push_box([-bw - 0.25, -bd * 0.55, 0.0], [-bw + 0.15, bd * 0.55, h * 0.45], metal_lead);
        mesh.push_box([bw - 0.15, -bd * 0.55, 0.0], [bw + 0.25, bd * 0.55, h * 0.45], metal_lead);
        // Subtle chamfer cap
        mesh.push_box([-bw * 0.88, -bd * 0.88, h], [bw * 0.88, bd * 0.88, h + 0.2], [0.28, 0.28, 0.32, 1.0]);
        return (mesh, ModelSource::ProceduralIpc);
    }

    if lib.contains("TO-252") || lib.contains("DPAK") || lib.contains("TO-263") || lib.contains("D2PAK") {
        // Power MOSFET DPAK / TO-252 with exposed heatsink tab
        let bw = w.max(5.5) * 0.42;
        let bd = d.max(5.5) * 0.42;
        // Metal tab extending back
        mesh.push_box([-bw * 0.82, 0.0, 0.0], [bw * 0.82, bd * 1.15, 0.55], metal_tab);
        // Epoxy body
        mesh.push_box([-bw, -bd * 0.55, 0.05], [bw, bd * 0.72, 2.3], epoxy_dark);
        // Front leads
        for lx in [-2.28f32, 2.28] {
            mesh.push_box([lx - 0.42, -bd * 1.18, 0.0], [lx + 0.42, -bd * 0.50, 0.52], metal_lead);
        }
        return (mesh, ModelSource::ProceduralIpc);
    }

    if lib.contains("QFN") || lib.contains("DFN") {
        // Leadless QFN/DFN IC with corner pin-1 marker
        let bw = (w.max(3.0) * 0.42).max(1.5);
        let bd = (d.max(3.0) * 0.42).max(1.5);
        mesh.push_box([-bw, -bd, 0.05], [bw, bd, 0.95], epoxy_dark);
        mesh.push_box([-bw * 0.95, -bd * 0.95, 0.0], [bw * 0.95, bd * 0.95, 0.08], metal_lead);
        mesh.push_cylinder(-bw * 0.65, bd * 0.65, 0.94, 1.0, 0.28, 12, pin1_dot);
        return (mesh, ModelSource::ProceduralIpc);
    }

    if lib.contains("SOIC") || lib.contains("TSSOP") || lib.contains("QFP") || lib.contains("SOT") || ref_pfx == "U" {
        // Gull-wing IC package
        let bw = (w.max(3.0) * 0.40).max(1.6);
        let bd = (d.max(3.0) * 0.44).max(1.6);
        let h = (w.max(d) * 0.25).clamp(1.1, 2.2);
        mesh.push_box([-bw, -bd, 0.15], [bw, bd, h], epoxy_dark);
        mesh.push_cylinder(-bw * 0.65, bd * 0.65, h - 0.01, h + 0.05, 0.28, 12, pin1_dot);
        // Side lead rails
        mesh.push_box([-bw - 0.55, -bd * 0.8, 0.0], [-bw + 0.05, bd * 0.8, 0.22], metal_lead);
        mesh.push_box([bw - 0.05, -bd * 0.8, 0.0], [bw + 0.55, bd * 0.8, 0.22], metal_lead);
        return (mesh, ModelSource::ProceduralIpc);
    }

    if ref_pfx == "R" || ref_pfx == "C" || ref_pfx == "D" || lib.contains("0805") || lib.contains("0603") || lib.contains("1206") || lib.contains("2512") {
        // 2-pad SMD chip passive / LED
        let bw = (w.max(1.6) * 0.46).max(0.8);
        let bd = (d.max(1.0) * 0.42).max(0.55);
        let h = (bd * 1.15).clamp(0.45, 1.4);
        let body_color = if ref_pfx == "C" {
            [0.62, 0.46, 0.28, 1.0] // MLCC tan
        } else if ref_pfx == "D" || lib.contains("LED") {
            [0.20, 0.82, 0.48, 0.92] // Translucent emerald LED dome
        } else {
            [0.12, 0.12, 0.14, 1.0] // Resistor dark body
        };
        let end_w = (bw * 0.34).max(0.22);
        mesh.push_box([-bw + end_w, -bd, 0.02], [bw - end_w, bd, h], body_color);
        mesh.push_box([-bw, -bd * 1.02, 0.0], [-bw + end_w, bd * 1.02, h * 0.98], metal_lead);
        mesh.push_box([bw - end_w, -bd * 1.02, 0.0], [bw, bd * 1.02, h * 0.98], metal_lead);
        return (mesh, ModelSource::ProceduralIpc);
    }

    // Tier 3 Courtyard proxy fallback
    let bw = (w.max(2.0) * 0.45).max(1.0);
    let bd = (d.max(2.0) * 0.45).max(1.0);
    mesh.push_box([-bw, -bd, 0.0], [bw, bd, 1.6], [0.42, 0.38, 0.56, 0.88]);
    (mesh, ModelSource::Placeholder)
}

fn footprint_span_mm(fp: &Footprint) -> (f32, f32) {
    if let Some((mn, mx)) = fp.courtyard_local_mm {
        let w = (mx[0] - mn[0]).abs();
        let d = (mx[1] - mn[1]).abs();
        if w > 0.2 && d > 0.2 {
            return (w, d);
        }
    }
    if fp.library_id.contains("2512") {
        (6.3, 3.2)
    } else if fp.library_id.contains("1206") {
        (3.2, 1.6)
    } else if fp.library_id.contains("0805") {
        (2.0, 1.25)
    } else if fp.library_id.contains("0603") {
        (1.6, 0.8)
    } else {
        (4.0, 4.0)
    }
}
