# I want to have a directory playback/8022fb87-daec-4cb5-a4c4-d153b27d345c/ with each game_id as a json file
import os
import json
import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tqdm import tqdm

ARC_COLORS = {
    0: (255, 255, 255),
    1: (204, 204, 204),
    2: (153, 153, 153),
    3: (102, 102, 102),
    4: (51, 51, 51),
    5: (0, 0, 0),
    6: (229, 58, 163),
    7: (255, 123, 204),
    8: (249, 60, 49),
    9: (30, 147, 255),
    10: (136, 216, 241),
    11: (255, 220, 0),
    12: (255, 133, 27),
    13: (146, 18, 49),
    14: (79, 204, 48),
    15: (163, 86, 214),
}




file_name = "ls20-9607627b.rulebased.40.4a99ef7b-75a5-4182-ba77-84ed3e9d1910.recording.jsonl"
guid = file_name.split(".")[-3]
# game_id = file_name.split(".")[0]
# I guess they are in correct order, but let's sort them just in case



with open(
    f"recordings/{file_name}.action.csv", newline="", encoding="utf-8"
) as action_file:
    actions = list(
        csv.DictReader(action_file, fieldnames=["action_counter", "action_name"])
    )

valid_frame= 0
with open("recordings/" + file_name) as f:



    for line_num, line in tqdm(enumerate(f)):
        # I want to bin them with game_id with the order of the timestamp
        
        line_info = json.loads(line)


        timestamp = line_info["timestamp"]
        data = line_info["data"]
        if "frame" not in data:
            print(data)
            continue

        
        
        frame = data["frame"]


        # print("frame level:", len(frame))
        # so 1 * 64 * 64 for now, each with 0 -15 valued
        # print(len(frame[0]))
        # print(len(frame[0][0]))

        ## use trivial loops to "draw" the frame with colors
        # then save with jpg/png format with the timestamp as the filename
        # use PIL to save the image
        img = [[ARC_COLORS[cell] for cell in row] for row in frame[0]]
        
        
        # I want ot make it 4 times bigger for better visualization
        img = np.array(img, dtype=np.uint8)
        
        resize_factor = 8
        img = np.repeat(img, resize_factor, axis=0)
        img = np.repeat(img, resize_factor, axis=1)
        arr = np.array(img, dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")

        # print(f"Saved frame for game_id {game_id} at timestamp {timestamp}")
        # can you make some words as annotation, say, add half size to this (64 * 4 , 64 * 4),
        # so that I can see the actions
        
        # print(data)
        # add half size to the image for annotation
        new_img = Image.new("RGB", (img.width + img.width // 2, img.height), (255, 255, 255))
        new_img.paste(img, (0, 0))
        img = new_img
        
        # add the action info
        text = (
            f"Round {actions[valid_frame]['action_counter']}: after "
            f"{actions[valid_frame]['action_name']}, the frame is LHS; "
        )
                # not fixed 5, 5 should be dynamic based on the number of lines
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        draw.text((img.width - img.width // 3 + 5, 15), text, fill=(255, 0, 0), font=font)
        
        for i, (key, value) in enumerate(data.items()):
            
            if key not in ["frame", "game_id", "guid", "action_input"]:
                # add info as text in the image, say, at the top left corner
                # use PIL to draw text


                # use the annotation part, each line is key: value
                text = f"{key}: {value}"
                # not fixed 5, 5 should be dynamic based on the number of lines
                draw.text((img.width - img.width // 3 + 5, 15 + i * 15), text, fill=(255, 0, 0), font=font)
        
        os.makedirs(f"playback/{guid}/", exist_ok=True)
        img.save(f"playback/{guid}/{timestamp}.png")
        valid_frame += 1
        
        
    # I want to into a video with ffmpeg each frame 1 second，sure, let's do it in an additional file
    
