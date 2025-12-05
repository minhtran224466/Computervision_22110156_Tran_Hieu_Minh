import cv2
import numpy as np
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os
import sys

# DPI / scaling attempts
try:
    # Windows DPI awareness
    from ctypes import windll
    windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

# Ensure Tk scaling not crazy (1.0 = 100%)
# Will apply after root created

# Globals
img = None
output_img = None
input_photo_ref = None
output_photo_ref = None

face_database = {
    "person1": r"C:\Users\Admin\Desktop\project\faces",
    "person2": r"C:\Users\Admin\Desktop\project\faces"
}

# ---------- Image functions (same as trước, rút gọn) ----------
def negative_image(image): return 255 - image
def thresholding(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    _,th=cv2.threshold(gray,128,255,cv2.THRESH_BINARY)
    return cv2.cvtColor(th,cv2.COLOR_GRAY2BGR)
def log_transform(image):
    c=255/np.log(1+np.max(image))
    return np.array(np.clip(c*np.log(1+image.astype(np.float64)),0,255),dtype=np.uint8)
def power_law_transform(image,gamma=0.5):
    return np.array(np.clip(255*(image/255)**gamma,0,255),dtype=np.uint8)
def histogram_equalization(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    eq=cv2.equalizeHist(gray)
    return cv2.cvtColor(eq,cv2.COLOR_GRAY2BGR)
def median_filter(image,ksize=5): return cv2.medianBlur(image,ksize)
def gaussian_filter(image,ksize=5): return cv2.GaussianBlur(image,(ksize,ksize),0)
def edge_detection(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,100,200)
    return cv2.cvtColor(edges,cv2.COLOR_GRAY2BGR)
def sharpen(image):
    kernel=np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(image,-1,kernel)
def rotate(image, angle=90):
    h,w=image.shape[:2]
    M=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
    return cv2.warpAffine(image,M,(w,h))
def flip_horizontal(image): return cv2.flip(image,1)
def flip_vertical(image): return cv2.flip(image,0)

def lowpass_fourier(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    f=np.fft.fft2(gray); fshift=np.fft.fftshift(f)
    rows,cols=gray.shape; crow,ccol=rows//2,cols//2
    D0=30
    H=np.zeros((rows,cols),np.float32)
    for i in range(rows):
        for j in range(cols):
            D=np.sqrt((i-crow)**2 + (j-ccol)**2)
            H[i,j]=np.exp(-(D**2)/(2*D0**2))
    fshift=fshift*H
    img_back=np.abs(np.fft.ifft2(np.fft.ifftshift(fshift)))
    img_back=(img_back-np.min(img_back))/np.max(img_back)*255
    return cv2.cvtColor(np.uint8(img_back),cv2.COLOR_GRAY2BGR)

def pca_face_recognition(image):
    """
    Phiên bản debug & robust:
    - In ra kiểm tra đường dẫn
    - Không return ngay khi gặp file thiếu, mà thu thập danh sách file hợp lệ
    - Kiểm tra cv2.imread != None
    - Trả về chuỗi thông báo để hiển thị lên result_label
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    try:
        gray_resized = cv2.resize(gray, (100, 100)).flatten()
    except Exception as e:
        return f"Recognition Failed (Input too small or error: {e})"

    # Debug: in ra thông tin folder / paths
    print("=== PCA DEBUG ===")
    valid_db = []
    missing = []
    unreadable = []

    for name, path in face_database.items():
        print(f"Checking: name={name}, path={path}")
        if not os.path.exists(path):
            missing.append(path)
            print(f"  -> NOT FOUND: {path}")
            continue
        # try to read the image
        db = cv2.imread(path)
        if db is None:
            unreadable.append(path)
            print(f"  -> EXISTS but cv2.imread returned None (unreadable): {path}")
            continue
        # convert to gray and resize
        try:
            db_gray = cv2.cvtColor(db, cv2.COLOR_BGR2GRAY)
            db_resized = cv2.resize(db_gray, (100, 100)).flatten()
            valid_db.append((name, db_resized))
            print(f"  -> OK: {path}, shape: {db.shape}")
        except Exception as e:
            unreadable.append(path)
            print(f"  -> Error processing file {path}: {e}")

    if len(valid_db) == 0:
        # build a helpful message listing what's wrong
        msg_parts = []
        if missing:
            msg_parts.append("Missing files: " + ", ".join(missing))
        if unreadable:
            msg_parts.append("Unreadable files: " + ", ".join(unreadable))
        if not msg_parts:
            msg = "No face database images found."
        else:
            msg = "Database error: " + " | ".join(msg_parts)
        print("=== PCA DEBUG END ===")
        return msg

    # compute distances to each valid db image
    min_dist = float('inf')
    recognized_name = "Unknown"
    for name, db_vec in valid_db:
        dist = np.linalg.norm(gray_resized - db_vec)
        print(f"Distance to {name}: {dist:.2f}")
        if dist < min_dist:
            min_dist = dist
            recognized_name = name

    print(f"Min distance: {min_dist:.2f}")

    # NOTE: threshold may need tuning. 5000 was from original code.
    # If your images are 100x100 grayscale, max distance ~ 255*sqrt(10000) ~ 2.55e5
    # So 5000 might be small if lighting/pose differ.
    threshold = 8000.0  # <-- cậu có thể điều chỉnh ngưỡng này
    if min_dist < threshold:
        return f"Recognized: {recognized_name} (dist {min_dist:.1f})"
    else:
        return f"Unknown (closest {min_dist:.1f})"


functions = [
    ("Negative", negative_image, "Đảo ngược màu"),
    ("Threshold", thresholding, "Phân ngưỡng"),
    ("Log", log_transform, "Log"),
    ("Power-law", power_law_transform, "Gamma"),
    ("Hist EQ", histogram_equalization, "Histogram EQ"),
    ("Median", median_filter, "Median"),
    ("Gaussian", gaussian_filter, "Gaussian"),
    ("Edges", edge_detection, "Canny"),
    ("Sharpen", sharpen, "Sharpen"),
    ("Rotate 90", lambda x: rotate(x,90), "Rotate"),
    ("Flip H", flip_horizontal, "Flip H"),
    ("Flip V", flip_vertical, "Flip V"),
    ("Low-pass FFT", lowpass_fourier, "Lowpass FFT"),
    ("PCA Face", pca_face_recognition, "Face Recog")
]

# ---------- GUI helper display (Canvas-based) ----------
def show_input_placeholder():
    input_canvas.delete("all")
    w = int(input_canvas['width']); h = int(input_canvas['height'])
    input_canvas.create_rectangle(1,1,w-1,h-1,outline='#000000')
    input_canvas.create_text(w//2, h//2, text="Click 'Load Image'", fill="#444", font=("Arial",12))

def display_image_on_input(image):
    global input_photo_ref
    input_canvas.delete("all")
    # convert BGR->RGB -> PIL
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # scale to fit canvas while preserving aspect
    cw = int(input_canvas['width']); ch = int(input_canvas['height'])
    h,w = img_rgb.shape[:2]
    ratio = min(cw/w, ch/h, 1.0)
    new_w,new_h = int(w*ratio), int(h*ratio)
    img_resized = cv2.resize(img_rgb,(new_w,new_h), interpolation=cv2.INTER_AREA)
    pil = Image.fromarray(img_resized)
    input_photo_ref = ImageTk.PhotoImage(pil)
    # center image
    x = (cw-new_w)//2; y = (ch-new_h)//2
    input_canvas.create_image(x, y, anchor='nw', image=input_photo_ref)

def display_output_on_canvas(image):
    global output_photo_ref, output_img
    output_img = image.copy()
    output_canvas_inner.delete("all")
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)
    output_photo_ref = ImageTk.PhotoImage(pil)
    output_canvas_inner.create_image(0, 0, anchor='nw', image=output_photo_ref)
    # resize scrollregion
    output_canvas.config(scrollregion=output_canvas_inner.bbox("all"))

def show_output_placeholder():
    output_canvas_inner.delete("all")
    ow = int(output_canvas_inner['width']); oh = int(output_canvas_inner['height'])
    output_canvas_inner.create_rectangle(1,1,ow-1,oh-1,outline='#000000')
    output_canvas_inner.create_text(ow//2, oh//2, text="Processing Result Here", fill="#444", font=("Arial",12))
    output_canvas.config(scrollregion=output_canvas_inner.bbox("all"))

def save_output():
    global output_img
    if output_img is None:
        messagebox.showwarning("Warning", "No output to save")
        return
    path = filedialog.asksaveasfilename(defaultextension=".png",
                                        filetypes=[("PNG","*.png"),("JPG","*.jpg"),("BMP","*.bmp")])
    if path:
        cv2.imwrite(path, output_img)
        messagebox.showinfo("Saved", "Saved successfully")

# ---------- Actions ----------
def load_image_action():
    global img
    path = filedialog.askopenfilename(filetypes=[("Image files","*.jpg *.png *.bmp")])
    if not path:
        return
    if not os.path.exists(path):
        messagebox.showerror("Error", f"File not found: {path}")
        return
    img = cv2.imread(path)
    if img is None:
        messagebox.showerror("Error", "Cannot read image (cv2.imread returned None)")
        return
    display_image_on_input(img)
    show_output_placeholder()
    result_label.config(text="Image loaded", fg="blue")
    print("Loaded image:", path, "size:", img.shape)

def process_function(func, info):
    global img
    if img is None:
        messagebox.showwarning("Warning","Please load image first")
        return
    if func == pca_face_recognition:
        res = pca_face_recognition(img)
        result_label.config(text=res, fg="red" if "Unknown" in res else "blue")
        show_output_placeholder()
    else:
        try:
            out = func(img)
            display_output_on_canvas(out)
            result_label.config(text=info, fg="green")
        except Exception as e:
            messagebox.showerror("Processing Error", str(e))
            result_label.config(text=f"Error: {e}", fg="red")

# ---------- Build GUI ----------
root = Tk()
root.title("Stable Image App")
root.geometry("1200x800")

# enforce scaling small if weird
try:
    root.tk.call('tk', 'scaling', 1.0)
except Exception:
    pass

# Grid layout: 2 columns (left fixed, right expands)
root.rowconfigure(0, weight=1)
root.columnconfigure(1, weight=1)  # right column expands

left_frame = Frame(root, bd=2, relief=RIDGE, bg="#e6f2ff")
left_frame.grid(row=0, column=0, sticky="ns", padx=8, pady=8)

right_frame = Frame(root, bd=2, relief=RIDGE, bg="#fff0e6")
right_frame.grid(row=0, column=1, sticky="nsew", padx=8, pady=8)

# Left: Input canvas + buttons
Label(left_frame, text="Input Image", bg="#e6f2ff", font=("Arial",14,"bold")).pack(pady=6)
input_canvas = Canvas(left_frame, width=420, height=420, bg="white", bd=2, relief=SOLID)
input_canvas.pack(padx=8, pady=6)
show_input_placeholder()

btn_load = Button(left_frame, text="Load Image", command=load_image_action, bg="#4da6ff", fg="white")
btn_load.pack(fill=X, padx=8, pady=(6,3))
btn_save = Button(left_frame, text="Save Output", command=save_output, bg="#33cc33", fg="white")
btn_save.pack(fill=X, padx=8, pady=(0,6))

# Right: Output with scrollbars
Label(right_frame, text="Output / Result", bg="#fff0e6", font=("Arial",14,"bold")).pack(pady=6)
# a canvas that holds an inner canvas (so we can scroll)
output_canvas = Canvas(right_frame, width=700, height=520, bg="#ffffff")
output_canvas.pack(side=LEFT, fill=BOTH, expand=True)
scroll_y = Scrollbar(right_frame, orient=VERTICAL, command=output_canvas.yview)
scroll_y.pack(side=RIGHT, fill=Y)
output_canvas.configure(yscrollcommand=scroll_y.set)

# inner canvas placed inside output_canvas
output_canvas_inner = Canvas(output_canvas, width=700, height=520, bg="#ffffff", bd=0, highlightthickness=0)
output_canvas.create_window((0,0), window=output_canvas_inner, anchor='nw')
show_output_placeholder()

result_label = Label(right_frame, text="Vui lòng tải ảnh để bắt đầu.", bg="#fff0e6")
result_label.pack(pady=6)

# Bottom function buttons frame
bottom = Frame(root)
bottom.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8, pady=(2,8))
bottom.columnconfigure(0, weight=1)

Label(bottom, text="Functions", font=("Arial",12,"bold")).pack(anchor='w', padx=4)

func_bar = Frame(bottom)
func_bar.pack(fill=X, padx=4, pady=4)

# create buttons horizontally with X scrollbar if overflow
for i,(name, func, info) in enumerate(functions):
    b = Button(func_bar, text=name, width=12,
               command=lambda f=func,iinfo=info: process_function(f,iinfo))
    b.grid(row=0, column=i, padx=4, pady=4)

# Debug prints to terminal to inspect geometry
def debug_geometry():
    print("Root size:", root.winfo_width(), "x", root.winfo_height())
    print("Left frame bbox:", left_frame.winfo_x(), left_frame.winfo_y(),
          left_frame.winfo_width(), left_frame.winfo_height())
    print("Input canvas size:", input_canvas['width'], input_canvas['height'])
    print("Current working dir:", os.getcwd())
    # check if there is a file named tkinter.py in cwd
    if os.path.exists(os.path.join(os.getcwd(), "tkinter.py")):
        print("Warning: Found tkinter.py in current dir (this can break imports)")

debug_btn = Button(bottom, text="Debug Geometry (print)", command=debug_geometry)
debug_btn.pack(anchor='e', padx=8)

# Run
root.mainloop()
