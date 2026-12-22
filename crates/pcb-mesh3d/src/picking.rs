use glam::Vec3;
use pcb_core::ElementId;

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    pub fn from_points(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    pub fn union(&self, other: &Aabb) -> Aabb {
        Aabb {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Slab ray-AABB intersection; returns entry distance `t >= 0` if hit.
    pub fn intersect_ray(&self, origin: Vec3, inv_dir: Vec3) -> Option<f32> {
        let mut tmin = 0.0f32;
        let mut tmax = f32::INFINITY;
        for axis in 0..3 {
            let t1 = (self.min[axis] - origin[axis]) * inv_dir[axis];
            let t2 = (self.max[axis] - origin[axis]) * inv_dir[axis];
            let lo = t1.min(t2);
            let hi = t1.max(t2);
            tmin = tmin.max(lo);
            tmax = tmax.min(hi);
            if tmax < tmin {
                return None;
            }
        }
        Some(tmin)
    }
}

#[derive(Debug, Clone)]
pub struct PickHit {
    pub element_id: ElementId,
    pub distance: f32,
    pub point_mm: [f32; 3],
}

#[derive(Debug, Clone)]
struct BvhNode {
    bounds: Aabb,
    left: usize,
    right: usize,
    item_start: usize,
    item_count: usize,
}

#[derive(Debug, Clone)]
struct PickItem {
    element_id: ElementId,
    bounds: Aabb,
    priority: u8,
}

/// AABB Bounding Volume Hierarchy for fast sub-millisecond hover & click picking.
#[derive(Debug, Clone, Default)]
pub struct BvhPicker {
    nodes: Vec<BvhNode>,
    items: Vec<PickItem>,
}

impl BvhPicker {
    pub fn build(entries: Vec<(ElementId, [f32; 3], [f32; 3])>) -> Self {
        let mut items: Vec<PickItem> = entries
            .into_iter()
            .map(|(id, min, max)| {
                let priority = match id {
                    ElementId::Probe(_) => 0,
                    ElementId::Footprint(_) => 1,
                    ElementId::Via(_) => 2,
                    ElementId::Pad(_) => 3,
                    ElementId::Segment(_) | ElementId::Arc(_) => 4,
                    ElementId::Zone(_) => 5,
                    ElementId::BoardSubstrate => 6,
                };
                PickItem {
                    element_id: id,
                    bounds: Aabb::from_points(min, max),
                    priority,
                }
            })
            .collect();

        if items.is_empty() {
            return Self::default();
        }

        let mut nodes = Vec::with_capacity(items.len() * 2);
        let len = items.len();
        build_node(&mut nodes, &mut items, 0, len);
        Self { nodes, items }
    }

    /// Returns all ray intersections ordered by `(priority_near_tie, distance)`.
    /// Clicking repeatedly at the same spot can cycle through hits cleanly.
    pub fn pick_ray(&self, origin: Vec3, dir: Vec3) -> Vec<PickHit> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let dir = dir.normalize_or_zero();
        let inv_dir = Vec3::new(
            if dir.x.abs() > 1e-8 { 1.0 / dir.x } else { f32::INFINITY },
            if dir.y.abs() > 1e-8 { 1.0 / dir.y } else { f32::INFINITY },
            if dir.z.abs() > 1e-8 { 1.0 / dir.z } else { f32::INFINITY },
        );

        let mut hits = Vec::new();
        let mut stack = vec![0usize];
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if node.bounds.intersect_ray(origin, inv_dir).is_none() {
                continue;
            }
            if node.item_count > 0 {
                for item in &self.items[node.item_start..node.item_start + node.item_count] {
                    if let Some(t) = item.bounds.intersect_ray(origin, inv_dir) {
                        hits.push((
                            item.priority,
                            PickHit {
                                element_id: item.element_id,
                                distance: t,
                                point_mm: (origin + dir * t).to_array(),
                            },
                        ));
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }

        hits.sort_by(|a, b| {
            // If two hits are within 2.5 mm depth, respect semantic priority (Component > Via > Pad > Trace > Zone > Board).
            if (a.1.distance - b.1.distance).abs() < 2.5 {
                a.0.cmp(&b.0).then_with(|| {
                    a.1.distance
                        .partial_cmp(&b.1.distance)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            } else {
                a.1.distance
                    .partial_cmp(&b.1.distance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }
        });
        hits.into_iter().map(|(_, h)| h).collect()
    }
}

fn build_node(nodes: &mut Vec<BvhNode>, items: &mut [PickItem], start: usize, end: usize) -> usize {
    let mut bounds = Aabb::empty();
    for item in &items[start..end] {
        bounds = bounds.union(&item.bounds);
    }

    let node_idx = nodes.len();
    let count = end - start;
    if count <= 4 {
        nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            item_start: start,
            item_count: count,
        });
        return node_idx;
    }

    let ext = [
        bounds.max[0] - bounds.min[0],
        bounds.max[1] - bounds.min[1],
        bounds.max[2] - bounds.min[2],
    ];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    items[start..end].sort_by(|a, b| {
        a.bounds.center()[axis]
            .partial_cmp(&b.bounds.center()[axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = start + count / 2;

    nodes.push(BvhNode {
        bounds,
        left: 0,
        right: 0,
        item_start: 0,
        item_count: 0,
    });
    let left = build_node(nodes, items, start, mid);
    let right = build_node(nodes, items, mid, end);
    nodes[node_idx].left = left;
    nodes[node_idx].right = right;
    node_idx
}
