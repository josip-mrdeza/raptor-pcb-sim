use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type MaterialId = String;

/// Physical material properties covering Phase 1 (electro-thermal) plus Phase 2-3
/// (mechanical/EM) fields so material cards stay forward-compatible.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    /// Electrical conductivity at 20 °C [S/m].
    pub electrical_conductivity_s_m: f64,
    /// Linear temperature coefficient of resistance [1/K].
    pub temp_coeff_per_k: f64,
    /// In-plane thermal conductivity [W/(m·K)].
    pub thermal_k_xy: f64,
    /// Through-plane thermal conductivity [W/(m·K)].
    pub thermal_k_z: f64,
    /// Mass density [kg/m³].
    pub density_kg_m3: f64,
    /// Specific heat capacity [J/(kg·K)].
    pub specific_heat_j_kgk: f64,
    /// Thermal surface emissivity [0..1].
    pub emissivity: f64,
    /// Relative permittivity ε_r (Phase 2/3).
    pub relative_permittivity: f64,
    /// Dielectric loss tangent tan δ (Phase 3).
    pub loss_tangent: f64,
    /// Young's modulus [GPa] (Phase 2).
    pub youngs_modulus_gpa: f64,
    /// Coefficient of thermal expansion [ppm/K] (Phase 2).
    pub cte_ppm_k: f64,
}

impl Material {
    /// Returns electrical conductivity [S/m] adjusted to temperature `temp_c`.
    pub fn conductivity_at_c(&self, temp_c: f64) -> f64 {
        if self.electrical_conductivity_s_m <= 0.0 {
            return 0.0;
        }
        let denom = (1.0 + self.temp_coeff_per_k * (temp_c - 20.0)).max(0.1);
        self.electrical_conductivity_s_m / denom
    }
}

/// Built-in and user-extensible engineering material catalog.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialLibrary {
    pub materials: BTreeMap<MaterialId, Material>,
}

impl Default for MaterialLibrary {
    fn default() -> Self {
        Self::default_engineering()
    }
}

impl MaterialLibrary {
    pub fn default_engineering() -> Self {
        let mut materials = BTreeMap::new();
        materials.insert(
            "copper".into(),
            Material {
                name: "Electrolytic Copper (ED Cu)".into(),
                electrical_conductivity_s_m: 5.96e7,
                temp_coeff_per_k: 0.00393,
                thermal_k_xy: 385.0,
                thermal_k_z: 385.0,
                density_kg_m3: 8960.0,
                specific_heat_j_kgk: 385.0,
                emissivity: 0.15,
                relative_permittivity: 1.0,
                loss_tangent: 0.0,
                youngs_modulus_gpa: 117.0,
                cte_ppm_k: 16.5,
            },
        );
        materials.insert(
            "fr4".into(),
            Material {
                name: "FR-4 Standard Tg150".into(),
                electrical_conductivity_s_m: 0.0,
                temp_coeff_per_k: 0.0,
                thermal_k_xy: 0.8,
                thermal_k_z: 0.3,
                density_kg_m3: 1850.0,
                specific_heat_j_kgk: 1100.0,
                emissivity: 0.85,
                relative_permittivity: 4.4,
                loss_tangent: 0.02,
                youngs_modulus_gpa: 24.0,
                cte_ppm_k: 14.0,
            },
        );
        materials.insert(
            "fr4_high_tg".into(),
            Material {
                name: "FR-4 High-Tg170".into(),
                electrical_conductivity_s_m: 0.0,
                temp_coeff_per_k: 0.0,
                thermal_k_xy: 0.9,
                thermal_k_z: 0.35,
                density_kg_m3: 1900.0,
                specific_heat_j_kgk: 1050.0,
                emissivity: 0.85,
                relative_permittivity: 4.2,
                loss_tangent: 0.015,
                youngs_modulus_gpa: 26.0,
                cte_ppm_k: 13.0,
            },
        );
        materials.insert(
            "soldermask".into(),
            Material {
                name: "LPI Soldermask".into(),
                electrical_conductivity_s_m: 0.0,
                temp_coeff_per_k: 0.0,
                thermal_k_xy: 0.25,
                thermal_k_z: 0.25,
                density_kg_m3: 1400.0,
                specific_heat_j_kgk: 1150.0,
                emissivity: 0.90,
                relative_permittivity: 3.3,
                loss_tangent: 0.025,
                youngs_modulus_gpa: 3.5,
                cte_ppm_k: 55.0,
            },
        );
        materials.insert(
            "sac305".into(),
            Material {
                name: "SAC305 Solder".into(),
                electrical_conductivity_s_m: 7.7e6,
                temp_coeff_per_k: 0.004,
                thermal_k_xy: 58.0,
                thermal_k_z: 58.0,
                density_kg_m3: 7400.0,
                specific_heat_j_kgk: 232.0,
                emissivity: 0.25,
                relative_permittivity: 1.0,
                loss_tangent: 0.0,
                youngs_modulus_gpa: 51.0,
                cte_ppm_k: 23.0,
            },
        );
        Self { materials }
    }

    pub fn copper(&self) -> &Material {
        self.materials
            .get("copper")
            .expect("copper material always present")
    }

    pub fn dielectric(&self, id: &str) -> &Material {
        self.materials
            .get(id)
            .or_else(|| self.materials.get("fr4"))
            .expect("fr4 material always present")
    }
}
