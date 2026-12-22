use glam::{Mat4, Vec3, Vec4};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPreset {
    Iso,
    Top,
    Bottom,
    Front,
}

/// Right-handed Z-up CAD orbit camera used by the 3D PCB viewport and BVH ray picker.
#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(30.0, -20.0, 0.8),
            yaw_rad: -0.68,
            pitch_rad: 0.78,
            distance: 90.0,
            fov_y_rad: 42.0f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    pub fn eye(&self) -> Vec3 {
        let (sp, cp) = self.pitch_rad.sin_cos();
        let (sy, cy) = self.yaw_rad.sin_cos();
        let dir = Vec3::new(cp * sy, -cp * cy, sp);
        self.target + dir * self.distance
    }

    pub fn view_matrix(&self) -> Mat4 {
        let up = if self.pitch_rad.abs() > 1.54 {
            Vec3::new(0.0, 1.0, 0.0)
        } else {
            Vec3::Z
        };
        let eye = self.eye();
        let f = (self.target - eye).normalize_or_zero();
        let s = f.cross(up).normalize_or_zero();
        let u = s.cross(f);
        Mat4::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let aspect = aspect.max(0.1);
        let z_near = 0.25f32;
        let z_far = 2000.0f32;
        let f = 1.0 / (self.fov_y_rad * 0.5).tan();
        let r = 1.0 / (z_near - z_far);
        // Right-handed perspective projecting into wgpu NDC z ∈ [0, 1].
        Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, z_far * r, -1.0),
            Vec4::new(0.0, 0.0, z_far * z_near * r, 0.0),
        )
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    pub fn orbit(&mut self, delta_px: [f32; 2]) {
        self.yaw_rad -= delta_px[0] * 0.0075;
        self.pitch_rad = (self.pitch_rad + delta_px[1] * 0.0075).clamp(-1.55, 1.55);
    }

    pub fn pan(&mut self, delta_px: [f32; 2], viewport_h: f32) {
        let view = self.view_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x).normalize_or_zero();
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y).normalize_or_zero();
        let scale = self.distance * 2.0 * (self.fov_y_rad * 0.5).tan() / viewport_h.max(100.0);
        self.target += (-right * delta_px[0] + up * delta_px[1]) * scale;
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (-scroll_delta * 0.0018).exp().clamp(0.75, 1.35);
        self.distance = (self.distance * factor).clamp(4.0, 600.0);
    }

    pub fn set_preset(&mut self, preset: CameraPreset, center: [f32; 3], span_mm: f32) {
        self.target = Vec3::from_array(center);
        self.distance = (span_mm * 1.45).max(20.0);
        match preset {
            CameraPreset::Iso => {
                self.yaw_rad = -0.68;
                self.pitch_rad = 0.78;
            }
            CameraPreset::Top => {
                self.yaw_rad = 0.0;
                self.pitch_rad = 1.545;
            }
            CameraPreset::Bottom => {
                self.yaw_rad = 0.0;
                self.pitch_rad = -1.545;
            }
            CameraPreset::Front => {
                self.yaw_rad = 0.0;
                self.pitch_rad = 0.12;
            }
        }
    }

    pub fn focus_point(&mut self, pos: [f32; 3], dist: f32) {
        self.target = Vec3::from_array(pos);
        self.distance = dist.clamp(6.0, 120.0);
    }

    /// Projects a 3D world-space point (mm) into normalized viewport coordinates `(u, v, ndc_z)`
    /// where `u, v ∈ [0, 1]` inside the viewport and `ndc_z ∈ [0, 1]` in front of the camera.
    pub fn world_to_viewport(&self, pos: Vec3, aspect: f32) -> Option<[f32; 3]> {
        let clip = self.view_proj(aspect) * Vec4::new(pos.x, pos.y, pos.z, 1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < 0.0 || ndc.z > 1.0 {
            return None;
        }
        let u = (ndc.x + 1.0) * 0.5;
        let v = (1.0 - ndc.y) * 0.5;
        if !(-0.05..=1.05).contains(&u) || !(-0.05..=1.05).contains(&v) {
            return None;
        }
        Some([u, v, ndc.z])
    }

    /// Computes a world-space picking ray `(origin, direction)` from normalized viewport coordinates `u, v ∈ [0, 1]`.
    pub fn screen_ray(&self, u: f32, v: f32, aspect: f32) -> (Vec3, Vec3) {
        let ndc_x = u * 2.0 - 1.0;
        let ndc_y = 1.0 - v * 2.0;
        let inv_vp = self.view_proj(aspect).inverse();
        let near = inv_vp * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let p_near = near.truncate() / near.w;
        let p_far = far.truncate() / far.w;
        let dir = (p_far - p_near).normalize_or_zero();
        (p_near, dir)
    }
}
