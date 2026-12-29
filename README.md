# Pet Shelter Photo Preparation using OpenCV

## Project Overview

This project focuses on preparing pet photographs for a machine learning model using OpenCV and NumPy.

A dog photograph is used to explore image loading, inspection, resizing, grayscale conversion, Gaussian blurring, Canny edge detection, and NumPy-based image creation.

## Tools and Libraries

- Python
- OpenCV (`opencv-python`)
- NumPy
- VS Code
- Python Virtual Environment

## Project Structure

```text
pet_shelter_photo_prep/
│
├── myenv/
├── outputs/
│   ├── dog_100.jpg
│   ├── dog_300.jpg
│   ├── dog_600.jpg
│   ├── dog_imperfect.jpg
│   ├── dog_blur_3.jpg
│   ├── dog_blur_9.jpg
│   ├── dog_blur_21.jpg
│   ├── edges_50_100.jpg
│   ├── edges_100_200.jpg
│   ├── edges_200_300.jpg
│   ├── edges_original.jpg
│   ├── edges_blurred.jpg
│   ├── black_image.jpg
│   ├── white_image.jpg
│   ├── diagonal_image.jpg
│   └── diagonal_edges.jpg
│
├── dogcv.jpg
├── main.py
└── README.md
```

## Practice Questions and Observations

### 1. Reading and Inspecting

**Q1. Load the colour image and a grayscale copy. Print the shape of both and explain why the shapes differ.**

- Colour image shape: `(468, 427, 3)`
- Grayscale image shape: `(468, 427)`

Both images have the same height and width, but the colour image has an additional dimension representing its three colour channels (BGR: Blue, Green and Red).

Each colour pixel stores three separate colour values, whereas each grayscale pixel stores a single brightness intensity value.

**Q2. Print the pixel value at one position in the colour and grayscale images.**

- Colour pixel value: `[113 155 190]`
- Grayscale pixel value: `161`

The colour pixel contains three intensity values in BGR order (Blue, Green and Red). The grayscale pixel contains only one intensity value representing brightness.

**Q3. What does `cv.imread()` return if the file name is wrong? How does the program check for it?**

`cv.imread()` returns `None` if the specified image file cannot be found or read.

The program checks this using an `if` condition:

```python
if error_img is None:
    print("Error: Image not found or could not be loaded.")
```

This prevents the program from attempting to process an image that was not loaded successfully.

### 2. Grayscale and Resizing

**Q4. Resize the image to 100 × 100, 300 × 300 and 600 × 600. What happens to the quality, and which size would you pick for a model?**

- 100 × 100: Fine details are lost because of the smaller number of pixels.
- 300 × 300: Offers a reasonable balance between image detail and size.
- 600 × 600: The image is enlarged, but additional details are not created. It may appear softer or pixelated.

I would choose 300 × 300 because it offers a reasonable balance between image quality and size.

**Q5. Resize the image to a different aspect ratio (500 × 100). What happens to the picture, and why can that be a problem?**

The output is a vertically compressed image because the image is forced into a new aspect ratio without preserving its original proportions.

This can affect the model because the distortion changes the original appearance and proportions of the animal, potentially affecting feature extraction and classification.

### 3. Blur and Edges

**Q6. Blur the image with kernel sizes (3, 3), (9, 9) and (21, 21). What happens as the kernel grows?**

The blurriness increases as the kernel size grows because more neighbouring pixels are considered during the Gaussian blur operation.

Excessive blurring can remove important features and fine details of the animal, which may affect the model's ability to classify it correctly.

**Q7. Run Canny with thresholds (50, 100), (100, 200) and (200, 300). What changes each time?**

- (50, 100): Detects more edges, including weaker ones, and has more noise.
- (100, 200): Detects fewer edges and has comparatively less noise.
- (200, 300): Detects mainly strong edges, losing smaller details.

The threshold pair (100, 200) gives a better outline of the dog because it captures useful details with comparatively less noise.

**Q8. Run Canny on the original image and on the blurred image. Which gives cleaner edges, and why?**

The original image contains more details, whereas the blurred image retains mainly the stronger edges.

Blurring reduces noise and small intensity variations in the image, preventing Canny from detecting unnecessary edges.

### 4. NumPy Images

**Q9. Create a 200 × 200 black image and a white one.**

- `np.zeros()` creates an array filled with zeros. Since zero represents black intensity, it produces a black image.
- `np.ones()` creates an array filled with ones. Multiplying it by 255 changes every pixel value to 255, producing a white image.

Both images have dimensions of 200 × 200 and use the `uint8` data type.

**Q10. Create a diagonal-line image with `np.eye` and run Canny on it.**

`np.eye(200)` creates a 200 × 200 identity matrix with ones along the main diagonal and zeros everywhere else.

Multiplying the matrix by 255 makes the diagonal white while keeping the background black.

Canny edge detection identifies the boundaries of the diagonal line, producing an edge representation of the image.

## Conclusion

Through this project, I explored basic image-processing techniques using OpenCV and NumPy.

I learned how image dimensions and colour channels work, how resizing affects image quality and proportions, how Gaussian blur reduces noise, and how Canny detects edges using different threshold values.

I also learned to create simple images directly using NumPy arrays and apply image-processing techniques to them.
