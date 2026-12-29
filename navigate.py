import heapq
import math
import os
import pickle


# -------------------------------------------------------------------
# 1. DIJKSTRA SHORTEST PATH FINDER
# -------------------------------------------------------------------
def find_shortest_path(graph, start_node, goal_node):
    distances = {node: float("inf") for node in graph}
    distances[start_node] = 0
    previous_nodes = {node: None for node in graph}

    pq = [(0, start_node)]

    while pq:
        current_dist, current_node = heapq.heappop(pq)

        if current_node == goal_node:
            break

        if current_dist > distances[current_node]:
            continue

        for neighbor, edge_data in graph[current_node]["neighbors"].items():
            weight = edge_data["weight_meters"]
            distance = current_dist + weight

            if distance < distances[neighbor]:
                distances[neighbor] = distance
                previous_nodes[neighbor] = current_node
                heapq.heappush(pq, (distance, neighbor))

    path = []
    curr = goal_node
    while curr is not None:
        path.append(curr)
        curr = previous_nodes[curr]
    path.reverse()

    if not path or path[0] != start_node:
        return []

    return path


# -------------------------------------------------------------------
# 2. LANDMARK & RELATIVE ANGLE HELPERS
# -------------------------------------------------------------------
def get_relative_side(heading_theta, landmark_theta):
    """Determines if a landmark is on the user's LEFT or RIGHT in Image Coordinates (Y-axis points DOWN).

    Positive diff = clockwise = RIGHT. Negative diff = counter-clockwise = LEFT.
    """
    diff = (landmark_theta - heading_theta + 180) % 360 - 180
    return "right" if diff > 0 else "left"


def get_turn_instruction(delta_theta):
    """Maps delta_theta (-180 to +180) to physical movement directions in screen space."""
    if -45 <= delta_theta <= 45:
        return "walk straight"
    elif 45 < delta_theta <= 135:
        return "turn right"
    elif -135 <= delta_theta < -45:
        return "turn left"
    else:
        return "turn around"


def resolve_image_path(curr_node_dict, curr_id, image_dir="landmarks"):
    """Resolves the landmark photo path.

    Checks node dictionary key 'image_path' first, falls back to
    <image_dir>/<curr_id>.jpg.
    """
    raw_path = curr_node_dict.get("image_path")

    if raw_path:
        abs_path = os.path.abspath(raw_path)
        if os.path.exists(abs_path):
            return abs_path

    # Fallback checking image folder by node ID
    fallback_path = os.path.abspath(os.path.join(image_dir, f"{curr_id}.jpg"))
    if os.path.exists(fallback_path):
        return fallback_path

    return None

def generate_instructions(graph, path, image_dir="landmarks", lang="en"):
    """Generates structured turn-by-turn navigation steps in English or Arabic."""
    if not path or len(path) < 2:
        msg = (
            "You are already at your destination or no path was found."
            if lang == "en"
            else "أنت بالفعل في وجهتك أو لم يتم العثور على مسار."
        )
        return [{"step_number": 1, "instruction": msg, "image_path": None}]

    steps = []
    just_changed_floors = False
    step_counter = 1

    for i in range(len(path) - 1):
        curr_id = path[i]
        next_id = path[i + 1]

        curr_node = graph[curr_id]
        next_node = graph[next_id]
        edge_info = curr_node["neighbors"][next_id]

        dist = edge_info["weight_meters"]
        z_shift = edge_info["z_change"]
        path_theta = edge_info["theta_degrees"]

        img_path = resolve_image_path(curr_node, curr_id, image_dir)
        landmark_side_en = get_relative_side(
            path_theta, curr_node["theta_landmark"]
        )

        # Handle Arabic vs English Names
        curr_name = (
            curr_node.get("name_ar", curr_node["name"])
            if lang == "ar"
            else curr_node["name"]
        )
        next_name = (
            next_node.get("name_ar", next_node["name"])
            if lang == "ar"
            else next_node["name"]
        )
        landmark_name = (
            curr_node.get("landmark_ar", curr_node["landmark"])
            if lang == "ar"
            else curr_node["landmark"]
        )

        # Handle Vertical Level Transitions
        if z_shift != 0:
            if lang == "ar":
                side_str = "يمينك" if landmark_side_en == "right" else "يسارك"
                action_str = (
                    "للأعلى" if z_shift > 0 else "للأسفل"
                )
                step_text = (
                    f"اجعل **{landmark_name}** على **{side_str}**، "
                    f"ثم خذ الدرج/المصعد **{action_str}** إلى الطابق {next_node['level']} "
                    f"والتجه نحو **{next_name}**."
                )
            else:
                step_text = (
                    f"Keep **{landmark_name}** on your **{landmark_side_en}**, "
                    f"then take the stairs/elevator **{'up' if z_shift > 0 else 'down'}** to Level {next_node['level']} "
                    f"and head toward **{next_name}**."
                )

            steps.append(
                {
                    "step_number": step_counter,
                    "instruction": step_text,
                    "image_path": img_path,
                }
            )
            step_counter += 1
            just_changed_floors = True
            continue

        # Determine horizontal turn prompt
        if i == 0 or just_changed_floors:
            turn_str_en = "walk straight"
            just_changed_floors = False
        else:
            prev_id = path[i - 1]
            prev_theta = graph[prev_id]["neighbors"][curr_id]["theta_degrees"]
            delta_theta = (path_theta - prev_theta + 180) % 360 - 180
            turn_str_en = get_turn_instruction(delta_theta)

        # Build dynamic prompt
        if lang == "ar":
            side_str = "يمينك" if landmark_side_en == "right" else "يسارك"
            turn_map_ar = {
                "walk straight": "واصل السير للأمام",
                "turn right": "انعطف يميناً",
                "turn left": "انعطف يساراً",
                "turn around": "استدر للخلف",
            }
            turn_str_ar = turn_map_ar.get(turn_str_en, turn_str_en)

            step_text = (
                f"اجعل **{landmark_name}** على **{side_str}**، "
                f"ثم **{turn_str_ar}** واقطع **{dist} متراً** حتى تصل إلى **{next_name}**."
            )
        else:
            step_text = (
                f"Keep **{landmark_name}** on your **{landmark_side_en}**, "
                f"then **{turn_str_en}** and walk **{dist} meters** until you reach **{next_name}**."
            )

        steps.append(
            {
                "step_number": step_counter,
                "instruction": step_text,
                "image_path": img_path,
            }
        )
        step_counter += 1

    # Arrival step
    final_id = path[-1]
    final_node = graph[final_id]
    final_img_path = resolve_image_path(final_node, final_id, image_dir)
    final_name = (
        final_node.get("name_ar", final_node["name"])
        if lang == "ar"
        else final_node["name"]
    )

    arrival_msg = (
        f"🎉 لقد وصلت إلى **{final_name}**."
        if lang == "ar"
        else f"🎉 You have arrived at **{final_name}**."
    )

    steps.append(
        {
            "step_number": step_counter,
            "instruction": arrival_msg,
            "image_path": final_img_path,
        }
    )

    return steps
# -------------------------------------------------------------------
# 3. STANDALONE TESTING
# -------------------------------------------------------------------
if __name__ == "__main__":
    if os.path.exists("campus_graph.pkl"):
        with open("campus_graph.pkl", "rb") as f:
            graph = pickle.load(f)

        start_vpr_node = 4  # HIAST ENTRANCE
        destination_node = 2  # training building

        node_path = find_shortest_path(
            graph, start_vpr_node, destination_node
        )
        print(f"Calculated Path: {node_path}\n")

        directions = generate_instructions(graph, node_path)
        print("--- Navigation Instructions ---")
        for step in directions:
            print(f"Step {step['step_number']}: {step['instruction']}")
            print(f"  Landmark Image: {step['image_path']}\n")
    else:
        print(
            "❌ 'campus_graph.pkl' not found. Run 'build_graph.py' first to generate it."
        )