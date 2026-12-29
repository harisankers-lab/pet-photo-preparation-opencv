import cv2 as cv
import numpy as np

# READING AND INSPECTING

color_img = cv.imread("dogcv.jpg")
gray_img = cv.cvtColor(color_img, cv.COLOR_BGR2GRAY)

print("Colour Image Shape:", color_img.shape)
print("Grayscale Image Shape:", gray_img.shape)

# Q1 Markdown:- 
## Shape of color image: (468, 427, 3) & Shape of Grayscale image: (468, 427)
## here both images have the same height and width but there is no third number for grayscale image, which is the color channels.
## Color Image has three color channels (BGR; Blue Green and Red), that is each pixel stores 3 seperate color values
## For grayscale image there are no color channels, each pixel holds only a single brightness intensity value.

print("Colour pixel value:", color_img[100, 150])
print("Grayscale pixel value:", gray_img[100, 150])

# Q2 Markdown:-
## The color one shows [113 155 190] and the order is Blue Green Red (BGR)
## Colour pixel value: [113 155 190] & Grayscale pixel value: 161

error_img = cv.imread("cat.jpg")

# Q3 Markdown:-
## cv.imread returns None
## the program can check for this by,

if error_img is None:
    print("Error: Image not found or could not be loaded.")
else:
    print("Image loaded successfully.")

# GRAYSCALE AND RESIZING

resize_100 = cv.resize(color_img, (100, 100))
resize_300 = cv.resize(color_img, (300, 300))
resize_600 = cv.resize(color_img, (600, 600))

cv.imshow("100 x 100", resize_100)
cv.imshow("300 x 300", resize_300)
cv.imshow("600 x 600", resize_600)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/dog_100.jpg", resize_100)
cv.imwrite("outputs/dog_300.jpg", resize_300)
cv.imwrite("outputs/dog_600.jpg", resize_600)

# Q4 Markdown:-
## the Quality drops when size is increased to (600 x 600) and finer details are lost for too small size (100 x 100)
## (300 x 300) offers best quality among the three and I would pick it for a model.

resize_imperfect = cv.resize(color_img, (500, 100))
cv.imshow("Imperfect image", resize_imperfect)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/dog_imperfect.jpg", resize_imperfect)

# Q5 Markdown:-
## The output is a vertically compressed image. This is because the image is forced to resize into a ratio without preserving its otiginal aspect ratio.
## This can affect the model badly, since the image is distorted here.

# BLUR AND EDGES

blur_3 = cv.GaussianBlur(color_img, (3, 3), 0)
blur_9 = cv.GaussianBlur(color_img, (9, 9), 0)
blur_21 = cv.GaussianBlur(color_img, (21, 21), 0)

cv.imshow("Blur 3x3", blur_3)
cv.imshow("Blur 9x9", blur_9)
cv.imshow("Blur 21x21", blur_21)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/dog_blur_3.jpg", blur_3)
cv.imwrite("outputs/dog_blur_9.jpg", blur_9)
cv.imwrite("outputs/dog_blur_21.jpg", blur_21)

# Q6 Markdown:-
## The bluriness increases as the kernel grows because more neighbouring pixels are considered during the Gaussian blur operation.

edge_1 = cv.Canny(color_img, 50, 100)
edge_2 = cv.Canny(color_img, 100, 200)
edge_3 = cv.Canny(color_img, 200, 300)

cv.imshow("Canny 50-100", edge_1)
cv.imshow("Canny 100-200", edge_2)
cv.imshow("Canny 200-300", edge_3)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/edges_50_100.jpg", edge_1)
cv.imwrite("outputs/edges_100_200.jpg", edge_2)
cv.imwrite("outputs/edges_200_300.jpg", edge_3)

# Q7 Markdown:-
## (50, 100): Detects more edges including weaker ones and has more noise
## (100,200): Detects fewer edges and has comparitevely less noise
## (200,300): Detects only main edges, losing smaller details
## The threshold (100,200) gives better outline of the dog as it also captures finer details but with less noise.

edges_original = cv.Canny(color_img, 100, 200)
edges_blurred = cv.Canny(blur_9, 100, 200)

cv.imshow("Edges - Original Image", edges_original)
cv.imshow("Edges - Blurred Image", edges_blurred)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/edges_original.jpg", edges_original)
cv.imwrite("outputs/edges_blurred.jpg", edges_blurred)

# Q8 Markdown:-
## On the original image, more details are present but on the blurred one only main edges are retained.
## Blurring reduces noise and small intensity variations in the image, preventing Canny from detecting unnecessary edges.

# NUMPY IMAGES

black_img = np.zeros((200, 200), dtype=np.uint8)

white_img = np.ones((200, 200), dtype=np.uint8) * 255

cv.imshow("Black Image", black_img)
cv.imshow("White Image", white_img)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/black_image.jpg", black_img)
cv.imwrite("outputs/white_image.jpg", white_img)


diagonal_img = np.eye(200, dtype=np.uint8) * 255

diagonal_edges = cv.Canny(diagonal_img, 100, 200)

cv.imshow("Diagonal Image", diagonal_img)
cv.imshow("Canny Edges", diagonal_edges)

cv.waitKey(0)
cv.destroyAllWindows()

cv.imwrite("outputs/diagonal_image.jpg", diagonal_img)
cv.imwrite("outputs/diagonal_edges.jpg", diagonal_edges)