"""
backend/cad/urdf_generator.py
Generates a minimal URDF file from an STL mesh using trimesh.
"""
import os
import logging
import xml.etree.ElementTree as ET

logger = logging.getLogger("rovix.cad")


def generate_urdf(stl_path: str, output_path: str, link_name: str = "generated_part") -> str:
    """
    Generate a minimal URDF file from an STL mesh.

    Uses trimesh (imported lazily) to compute bounding box, mass estimate,
    and inertia tensor for the visual/collision/inertial tags.
    """
    import trimesh  # lazy import — trimesh is heavy

    mesh = trimesh.load(stl_path)

    # Bounding box dimensions in metres (URDF uses metres)
    bounds = mesh.bounding_box.extents / 1000.0  # mm → m
    cx, cy, cz = bounds

    # Mass estimate: assume PLA plastic density ~1250 kg/m³
    volume_m3 = (mesh.volume or 1.0) / 1e9  # mm³ → m³
    density = 1250.0  # kg/m³ (PLA)
    mass_kg = max(volume_m3 * density, 0.001)

    # Inertia: use bounding box approximation (solid cuboid)
    ixx = (mass_kg / 12.0) * (cy ** 2 + cz ** 2)
    iyy = (mass_kg / 12.0) * (cx ** 2 + cz ** 2)
    izz = (mass_kg / 12.0) * (cx ** 2 + cy ** 2)

    # Build URDF XML
    robot = ET.Element("robot", name="generated_robot")

    link = ET.SubElement(robot, "link", name=link_name)

    # --- Inertial ---
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{mass_kg:.6f}")
    ET.SubElement(inertial, "inertia",
                  ixx=f"{ixx:.8f}", ixy="0", ixz="0",
                  iyy=f"{iyy:.8f}", iyz="0",
                  izz=f"{izz:.8f}")

    # --- Visual ---
    visual = ET.SubElement(link, "visual")
    ET.SubElement(visual, "origin", xyz="0 0 0", rpy="0 0 0")
    vis_geom = ET.SubElement(visual, "geometry")
    # Reference the STL filename (relative)
    ET.SubElement(vis_geom, "mesh", filename=os.path.basename(stl_path), scale="0.001 0.001 0.001")
    vis_mat = ET.SubElement(visual, "material", name="grey")
    ET.SubElement(vis_mat, "color", rgba="0.7 0.7 0.7 1.0")

    # --- Collision ---
    collision = ET.SubElement(link, "collision")
    ET.SubElement(collision, "origin", xyz="0 0 0", rpy="0 0 0")
    col_geom = ET.SubElement(collision, "geometry")
    ET.SubElement(col_geom, "mesh", filename=os.path.basename(stl_path), scale="0.001 0.001 0.001")

    # Write URDF
    tree = ET.ElementTree(robot)
    ET.indent(tree, space="  ")
    tree.write(output_path, xml_declaration=True, encoding="utf-8")

    logger.info(f"[URDF] Generated: {output_path}  mass={mass_kg:.4f}kg  bounds={cx:.3f}x{cy:.3f}x{cz:.3f}m")
    return output_path
