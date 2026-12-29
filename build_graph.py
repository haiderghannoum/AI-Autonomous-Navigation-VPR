import math
import os
import pickle
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
# -------------------------------------------------------------------
# 1. SET SCALE METRIC
# Replace this with your calculated value: (Pixel Distance / 50.03)
# -------------------------------------------------------------------
PIXELS_PER_METER = 10.0  # Example placeholder


def calculate_theta_landmark(node_coords, landmark_coords):
    """Calculates the absolute heading angle (0 to 360 degrees) from a Node [x, y] to its assigned Landmark [x, y]."""
    x_node, y_node = node_coords[0], node_coords[1]
    x_lm, y_lm = landmark_coords[0], landmark_coords[1]

    theta_rad = math.atan2(y_lm - y_node, x_lm - x_node)
    theta_deg = math.degrees(theta_rad) % 360
    return round(theta_deg, 2)


def calculate_edge_properties(coords1, coords2, ppm):
    """Calculates physical distance in meters, heading angle Theta (0-360 deg),

    and checks for floor level transitions (Z-axis).
    """
    x1, y1, z1 = coords1
    x2, y2, z2 = coords2

    # 2D horizontal pixel distance
    pixel_dist = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    meters = pixel_dist / ppm

    # Standard heading angle in degrees (horizontal plane)
    theta_rad = math.atan2(y2 - y1, x2 - x1)
    theta_deg = math.degrees(theta_rad) % 360

    # Determine level shift
    level_change = (
        z2 - z1
    )  # e.g., +1 means going up a floor, 0 means same floor

    return round(meters, 2), round(theta_deg, 2), level_change


# -------------------------------------------------------------------
# 2. DEFINE CAMPUS NODES WITH 3D COORDINATES [x, y, z]
# -------------------------------------------------------------------
nodes = {
    1: {
        "name": "library",
        "coords": [1043, 526, 1],
        "landmark_name": "library door",
        "landmark_coords": [1076, 526],
        "image_path": os.path.join(PROJECT_DIR, "landmark_img", "class 1", "IMG_20260513_150557.jpg"),
        "name_ar": "المكتبة"
    },
    2: {
        "name": "training building",
        "coords": [953, 565, 1],
        "landmark_name": "training building entrance",
        "landmark_coords": [962, 528],
        "image_path": os.path.join(PROJECT_DIR, "landmark_img", "class2", "IMG_20260513_150823.jpg"),
        "name_ar": "مبنى التدريب"
    },
    3: {
        "name": "1st licturer hall",
        "coords": [1176, 502, 1],
        "landmark_name": "entrance to 1st licturer hall",
        "landmark_coords": [1168, 462],
        "image_path": os.path.join(PROJECT_DIR, "landmark_img", "class3", "IMG_20260513_151129.jpg"),
        "name_ar": "قاعة المحاضرات الأولى"
    },
    4: {
        "name": "HIAST ENTRANCE",
        "coords": [848, 277, 2],
        "landmark_name": "language building",
        "landmark_coords": [1132, 378],
        "image_path": os.path.join(PROJECT_DIR, "landmark_img", "class4", "IMG_20260513_152024.jpg"),
        "name_ar": "مدخل المعهد العالي"
    },
    5: {
        "name": "student affaires",
        "coords": [992, 477, 2],
        "landmark_name": "student affaires entrance",
        "landmark_coords": [992, 463],
        "image_path": os.path.join(PROJECT_DIR, "landmark_img", "class5", "IMG_20260513_151518.jpg"),
        "name_ar": "شؤون الطلاب"
    },
}

# -------------------------------------------------------------------
# 3. DEFINE PHYSICAL CONNECTIONS (EDGES)
# -------------------------------------------------------------------
connections = [(1, 2), (1, 3), (1, 5), (3, 4), (4, 5)]

# -------------------------------------------------------------------
# 4. COMPILE THE 3D GRAPH STRUCTURE
# -------------------------------------------------------------------
campus_graph = {}

for node_id, data in nodes.items():
    theta_lm = calculate_theta_landmark(
        data["coords"], data["landmark_coords"]
    )

    # Normalize absolute path to ensure os.path.exists() can locate the file
    norm_image_path = (
        os.path.abspath(data["image_path"]) if data.get("image_path") else None
    )

    campus_graph[node_id] = {
        "name": data["name"],
        "landmark": data["landmark_name"],
        "theta_landmark": theta_lm,
        "coords": data["coords"],
        "level": data["coords"][2],
        "image_path": norm_image_path,  # FIXED: Passed image_path into compiled dictionary
        "neighbors": {},
        "name_ar": data["name_ar"]
    }

for src, dst in connections:
    coords_src = nodes[src]["coords"]
    coords_dst = nodes[dst]["coords"]

    # Forward direction
    dist_fw, theta_fw, z_change_fw = calculate_edge_properties(
        coords_src, coords_dst, PIXELS_PER_METER
    )
    campus_graph[src]["neighbors"][dst] = {
        "weight_meters": dist_fw,
        "theta_degrees": theta_fw,
        "z_change": z_change_fw,
    }

    # Reverse direction
    dist_bw, theta_bw, z_change_bw = calculate_edge_properties(
        coords_dst, coords_src, PIXELS_PER_METER
    )
    campus_graph[dst]["neighbors"][src] = {
        "weight_meters": dist_bw,
        "theta_degrees": theta_bw,
        "z_change": z_change_bw,
    }

with open("campus_graph.pkl", "wb") as f:
    pickle.dump(campus_graph, f)

print("✅ 'campus_graph.pkl' updated successfully!")

# Quick assertion verification check
print("\n--- Image Path Verification ---")
for nid, ndata in campus_graph.items():
    img_p = ndata.get("image_path")
    exists = os.path.exists(img_p) if img_p else False
    status = "EXISTS" if exists else "MISSING / NOT FOUND"
    print(f"Node {nid} ({ndata['name']}): {img_p} -> [{status}]")