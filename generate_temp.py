import cv2
import numpy as np
import os

def create_character_templates(output_dir="data/templates"):
    os.makedirs(output_dir,exist_ok=True)
    characters = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    
    tmpl_w,tmpl_h=30,50
    
    for char in characters:
        
        canvas=np.zeros((100,100),dtype=np.uint8)
        
       
        font=cv2.FONT_HERSHEY_SIMPLEX
        font_scale=2.2
        thickness=5
        text_size=cv2.getTextSize(char,font,font_scale,thickness)[0]
        
        text_x=(100 - text_size[0]) // 2
        text_y=(100 + text_size[1]) // 2
        cv2.putText(canvas, char, (text_x, text_y), font, font_scale, 255, thickness)
        
        
        coords=cv2.findNonZero(canvas)
        x, y, w, h=cv2.boundingRect(coords)
        cropped_char=canvas[y:y+h, x:x+w]
        
       
        resized_char=cv2.resize(cropped_char,(tmpl_w,tmpl_h))
        
       
        cv2.imwrite(os.path.join(output_dir,f"{char}.png"),resized_char)
        
    print(f"Generated {len(characters)} character templates in '{output_dir}'.")

if __name__ == "__main__":
    create_character_templates()