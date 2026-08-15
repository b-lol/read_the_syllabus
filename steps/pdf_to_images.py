from pdf2image import convert_from_path
#function takes a PDF path can returns a list of PIL images
from pathlib import Path
#a class for handling file and directory paths in a cross platform way

def pdf_to_images(pdf_path:str, output_dir: str = "output/pages") -> list:
    #Creat the output directorty if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    #Render each PDF page as a PIL image at 200 dpi
    images = convert_from_path(pdf_path,dpi = 200)

    image_paths = []
    for i, image in enumerate(images):
        #Build a filename like page_1.png, page_2.png etc
        image_path = f"{output_dir}/page_{i+1}.png"

        #save the image to disk
        image.save(image_path, "PNG")

        #Track the path so we can pass it to the next step
        image_paths.append(image_path)

    #return the list of saved image paths
    return image_paths


