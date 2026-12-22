
import streamlit as st
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

st.set_page_config(
    page_title="KidneyScan AI",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).parent

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101C35, #080F20 65%);
}
[data-testid="stSidebar"] {
    background: #0C172D;
    border-right: 1px solid #263B60;
}
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #142440, #10192D);
    border: 1px solid #29446D;
    border-radius: 15px;
    padding: 22px;
}
[data-testid="stMetricLabel"] {
    color: #94A3B8;
}
[data-testid="stMetricValue"] {
    color: #FFFFFF;
}
.hero {
    background: linear-gradient(120deg, #102344, #123568);
    border: 1px solid #29558C;
    border-radius: 18px;
    padding: 32px;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 32px;
}
.hero p {
    color: #CBD5E1;
    font-size: 16px;
    line-height: 1.8;
}
.tag {
    color: #22D3EE;
    background: #123D58;
    border: 1px solid #167D9A;
    border-radius: 20px;
    padding: 7px 15px;
    font-size: 12px;
    font-weight: bold;
}
.pipeline {
    background: #102440;
    border: 1px solid #294C7A;
    border-radius: 12px;
    padding: 20px 10px;
    text-align: center;
    min-height: 145px;
}
.pipeline h4 {
    color: #22D3EE;
}
.pipeline p {
    color: #CBD5E1;
    font-size: 13px;
}
.stButton > button {
    background: #0284C7;
    color: white;
    border-radius: 8px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_csv(filename):
    path = BASE / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

dataset = load_csv("Kidney_CT_Features.csv")
comparison = load_csv("Model_Comparison.csv")
importance = load_csv("Feature_Importance.csv")

model_ready = (BASE / "Kidney_CT_Model.pkl").exists()

if not comparison.empty:
    best = comparison.loc[comparison["Accuracy"].idxmax()]
    best_accuracy = f'{best["Accuracy"] * 100:.2f}%'
else:
    best_accuracy = "Unavailable"

st.sidebar.title("🩻 KidneyScan AI")

st.sidebar.markdown(
    "**DSC4019 – Digital Image Processing**"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home Dashboard",
        "📊 Dataset Overview",
        "📤 Upload CT Scan",
        "⚙️ Image Preprocessing",
        "✨ Image Enhancement",
        "📈 Histogram Analysis",
        "🌊 Frequency Domain Analysis",
        "🗜️ Image Compression",
        "🔍 Segmentation and Edge Detection",
        "🧩 Morphological Operations",
        "🧬 Feature Extraction",
        "🧠 AI Kidney Classification",
        "🏅 Model Training Summary",
        "📉 Model Evaluation",
        "📄 Results and Reports",
        "ℹ️ About the Project"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.subheader("System Status")

st.sidebar.write(
    "Dataset:", "🟢 Available" if not dataset.empty else "🔴 Missing"
)

st.sidebar.write(
    "Random Forest:", "🟢 Ready" if model_ready else "🔴 Missing"
)

st.sidebar.write(
    "Active CT:",
    st.session_state.get("filename", "None loaded")
)

st.sidebar.caption("Academic research platform")

if page == "🏠 Home Dashboard":

    st.markdown("""
    <div class="hero">
        <span class="tag">
        DSC4019 · DIGITAL IMAGE PROCESSING · M.TECH DATA SCIENCE
        </span>
        <h1>🩻 AI-Based Kidney CT Scan Analysis & Classification System</h1>
        <p>
        End-to-end Digital Image Processing workbench integrated
        with Classical Machine Learning using GLCM texture,
        intensity, shape and edge features for multiclass
        kidney CT image classification.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("DATASET IMAGES", f"{len(dataset):,}")
    col2.metric("TARGET CLASSES", "4")
    col3.metric("ML ALGORITHMS", len(comparison))
    col4.metric("BEST TEST ACCURACY", best_accuracy)

    st.subheader("🔄 End-to-End Processing & AI Pipeline")

    stages = [
        ("1. Acquire", "Upload and validate CT images"),
        ("2. Preprocess", "Grayscale, resize and filtering"),
        ("3. DIP Analysis", "CLAHE, FFT, segmentation and morphology"),
        ("4. Features", "GLCM, intensity, shape and edges"),
        ("5. Classical ML", "Logistic Regression, RF and SVM"),
        ("6. Reports", "Evaluation metrics and result export")
    ]

    columns = st.columns(6)

    for col, (title, description) in zip(columns, stages):
        col.markdown(
            f"""
            <div class="pipeline">
                <h4>{title}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.subheader("🧠 Model Registry Summary")

    if not comparison.empty:

        registry = comparison.copy()

        registry["Accuracy"] *= 100
        registry["Precision"] *= 100
        registry["Recall"] *= 100
        registry["F1 Score"] *= 100

        st.dataframe(
            registry.round(2),
            hide_index=True,
            use_container_width=True
        )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("📊 Dataset Distribution")

        if not dataset.empty:
            st.bar_chart(dataset["Label"].value_counts())

    with col2:

        st.subheader("📈 Model Performance")

        if not comparison.empty:
            st.bar_chart(
                comparison.set_index("Model")[
                    ["Accuracy", "F1 Score"]
                ]
            )

    st.subheader("🧬 Feature Importance")

    if not importance.empty:

        st.bar_chart(
            importance.set_index("Feature")["Importance"],
            horizontal=True
        )

    st.info(
        "Academic research demonstration only. "
        "Image-level evaluation; patient-wise validation is pending. "
        "Not intended for clinical diagnosis."
    )

    st.divider()

    st.caption(
        "Suresh Krishna | 20262DSC0016 | "
        "M.Tech Data Science | Presidency University, Bengaluru"
    )



elif page == "📊 Dataset Overview":

    st.header("📊 Kidney CT Dataset Overview")

    if dataset.empty:
        st.error("Dataset CSV not found.")

    else:
        counts = dataset["Label"].value_counts()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Images", f"{len(dataset):,}")
        col2.metric("Classes", dataset["Label"].nunique())
        col3.metric("Numerical Features", 15)
        col4.metric("Missing Values", dataset.isnull().sum().sum())

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Class Distribution")
            st.bar_chart(counts)

        with col2:
            st.subheader("Class Proportion")

            fig, ax = plt.subplots()

            ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.1f%%",
                colors=["#38BDF8", "#34D399", "#FBBF24", "#A78BFA"]
            )

            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Extracted Dataset Preview")
        st.dataframe(dataset.head(100), hide_index=True)

        st.subheader("Statistical Summary")
        st.dataframe(dataset.describe().round(4))

        st.download_button(
            "Download Feature Dataset",
            dataset.to_csv(index=False),
            "Kidney_CT_Features.csv",
            "text/csv"
        )

elif page == "📤 Upload CT Scan":

    st.header("📤 Upload Kidney CT Scan")

    uploaded = st.file_uploader(
        "Select CT Scan Image",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded is not None:

        buffer = np.frombuffer(
            uploaded.getvalue(), dtype=np.uint8
        )

        image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)

        if image is None:
            st.error("Invalid image file.")
            st.stop()

        st.session_state["original"] = image
        st.session_state["image"] = cv2.resize(image, (256, 256))
        st.session_state["filename"] = uploaded.name

        st.success("CT scan uploaded successfully")

    if "image" in st.session_state:

        image = st.session_state["original"]

        col1, col2, col3 = st.columns(3)

        col1.metric("Height", image.shape[0])
        col2.metric("Width", image.shape[1])
        col3.metric("Channels", 1)

        col1, col2 = st.columns(2)

        col1.image(
            image,
            caption="Original CT Scan",
            use_container_width=True
        )

        col2.image(
            st.session_state["image"],
            caption="Resized CT Scan – 256 × 256",
            use_container_width=True
        )

elif page == "⚙️ Image Preprocessing":

    st.header("⚙️ CT Image Preprocessing")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["original"]

        size = st.select_slider(
            "Target Image Size",
            options=[64, 128, 256, 512],
            value=256
        )

        method = st.selectbox(
            "Noise Reduction",
            ["None", "Gaussian Filter", "Median Filter", "Bilateral Filter"]
        )

        output = cv2.resize(img, (size, size))

        if method == "Gaussian Filter":
            output = cv2.GaussianBlur(output, (5, 5), 0)

        elif method == "Median Filter":
            output = cv2.medianBlur(output, 5)

        elif method == "Bilateral Filter":
            output = cv2.bilateralFilter(output, 9, 75, 75)

        col1, col2 = st.columns(2)

        col1.image(
            img,
            caption="Original Image",
            use_container_width=True
        )

        col2.image(
            output,
            caption="Preprocessed Image",
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Output Size", f"{size} × {size}")
        col2.metric("Mean Intensity", f"{output.mean():.2f}")
        col3.metric("Standard Deviation", f"{output.std():.2f}")

        st.session_state["preprocessed"] = output

        _, encoded = cv2.imencode(".png", output)

        st.download_button(
            "Download Preprocessed Image",
            encoded.tobytes(),
            "preprocessed_ct.png",
            "image/png"
        )

elif page == "✨ Image Enhancement":

    st.header("✨ CT Image Enhancement")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]

        method = st.selectbox(
            "Enhancement Technique",
            [
                "Histogram Equalization",
                "CLAHE",
                "Brightness and Contrast",
                "Sharpening",
                "Gaussian Filter",
                "Median Filter"
            ]
        )

        if method == "Histogram Equalization":
            output = cv2.equalizeHist(img)

        elif method == "CLAHE":
            clip = st.slider("Clip Limit", 1.0, 10.0, 2.0)
            output = cv2.createCLAHE(
                clipLimit=clip,
                tileGridSize=(8, 8)
            ).apply(img)

        elif method == "Brightness and Contrast":
            alpha = st.slider("Contrast", 0.5, 3.0, 1.0)
            beta = st.slider("Brightness", -100, 100, 0)
            output = np.clip(
                img.astype(float) * alpha + beta, 0, 255
            ).astype(np.uint8)

        elif method == "Sharpening":
            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])
            output = cv2.filter2D(img, -1, kernel)

        elif method == "Gaussian Filter":
            k = st.select_slider(
                "Kernel Size", [3, 5, 7, 9, 11], value=5
            )
            output = cv2.GaussianBlur(img, (k, k), 0)

        else:
            k = st.select_slider(
                "Kernel Size", [3, 5, 7, 9, 11], value=5
            )
            output = cv2.medianBlur(img, k)

        col1, col2 = st.columns(2)

        col1.image(img, caption="Original Image",
                   use_container_width=True)

        col2.image(output, caption=method,
                   use_container_width=True)

        from skimage.metrics import mean_squared_error
        from skimage.metrics import peak_signal_noise_ratio
        from skimage.metrics import structural_similarity

        mse = mean_squared_error(img, output)
        psnr = peak_signal_noise_ratio(img, output, data_range=255)
        ssim = structural_similarity(img, output, data_range=255)

        col1, col2, col3 = st.columns(3)

        col1.metric("MSE", f"{mse:.2f}")
        col2.metric("PSNR", f"{psnr:.2f} dB")
        col3.metric("SSIM", f"{ssim:.4f}")

        st.session_state["enhanced"] = output

        _, encoded = cv2.imencode(".png", output)

        st.download_button(
            "Download Enhanced Image",
            encoded.tobytes(),
            "enhanced_ct.png",
            "image/png"
        )

elif page == "📈 Histogram Analysis":

    st.header("📈 Pixel Intensity Histogram Analysis")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]

        equalized = cv2.equalizeHist(img)

        clahe = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8, 8)
        ).apply(img)

        images = [img, equalized, clahe]

        titles = [
            "Original Image",
            "Histogram Equalization",
            "CLAHE"
        ]

        columns = st.columns(3)

        for col, image, title in zip(columns, images, titles):

            with col:
                st.image(
                    image, caption=title,
                    use_container_width=True
                )

                fig, ax = plt.subplots(figsize=(5, 3))

                ax.hist(
                    image.ravel(),
                    bins=256,
                    range=(0, 256),
                    color="#0284C7"
                )

                ax.set_xlabel("Pixel Intensity")
                ax.set_ylabel("Frequency")

                st.pyplot(fig)
                plt.close(fig)

        st.subheader("Combined Histogram Comparison")

        fig, ax = plt.subplots(figsize=(12, 4))

        for image, title in zip(images, titles):
            ax.hist(
                image.ravel(),
                bins=256,
                range=(0, 256),
                histtype="step",
                linewidth=1.5,
                label=title
            )

        ax.legend()
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Frequency")

        st.pyplot(fig)
        plt.close(fig)

        statistics = pd.DataFrame({
            "Technique": titles,
            "Mean": [i.mean() for i in images],
            "Standard Deviation": [i.std() for i in images],
            "Minimum": [i.min() for i in images],
            "Maximum": [i.max() for i in images]
        })

        st.dataframe(statistics.round(3), hide_index=True)

elif page == "🌊 Frequency Domain Analysis":

    st.header("🌊 Frequency Domain Analysis")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]

        radius = st.slider("Frequency Cutoff Radius", 5, 120, 30)

        fft = np.fft.fftshift(np.fft.fft2(img))

        magnitude = np.log1p(np.abs(fft))

        rows, cols = img.shape

        mask = np.zeros((rows, cols), np.uint8)

        cv2.circle(
            mask,
            (cols // 2, rows // 2),
            radius, 1, -1
        )

        low = np.real(
            np.fft.ifft2(
                np.fft.ifftshift(fft * mask)
            )
        )

        high = np.real(
            np.fft.ifft2(
                np.fft.ifftshift(fft * (1 - mask))
            )
        )

        def normalize(x):
            return cv2.normalize(
                x, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)

        col1, col2 = st.columns(2)

        col1.image(
            img, caption="Original CT",
            use_container_width=True
        )

        col2.image(
            normalize(magnitude),
            caption="FFT Magnitude Spectrum",
            use_container_width=True
        )

        col3, col4 = st.columns(2)

        col3.image(
            np.clip(low, 0, 255).astype(np.uint8),
            caption="Low-Pass Filtering",
            use_container_width=True
        )

        col4.image(
            normalize(np.abs(high)),
            caption="High-Pass Filtering",
            use_container_width=True
        )

        st.subheader("Frequency Filter Mask")

        st.image(mask * 255, width=300)

        total_energy = np.sum(np.abs(fft) ** 2)
        low_energy = np.sum(np.abs(fft * mask) ** 2)

        percentage = (
            low_energy / total_energy * 100
            if total_energy > 0 else 0
        )

        col1, col2 = st.columns(2)

        col1.metric("Low Frequency Energy", f"{percentage:.2f}%")
        col2.metric("High Frequency Energy", f"{100-percentage:.2f}%")

elif page == "🗜️ Image Compression":

    st.header("🗜️ CT Image Compression Analysis")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]

        quality = st.slider("JPEG Quality", 10, 100, 80)

        success, encoded = cv2.imencode(
            ".jpg", img,
            [cv2.IMWRITE_JPEG_QUALITY, quality]
        )

        decoded = cv2.imdecode(
            encoded, cv2.IMREAD_GRAYSCALE
        )

        raw_size = img.nbytes / 1024
        compressed_size = encoded.nbytes / 1024

        ratio = raw_size / compressed_size
        reduction = (1 - compressed_size / raw_size) * 100

        from skimage.metrics import peak_signal_noise_ratio
        from skimage.metrics import structural_similarity

        psnr = peak_signal_noise_ratio(
            img, decoded, data_range=255
        )

        ssim = structural_similarity(
            img, decoded, data_range=255
        )

        col1, col2 = st.columns(2)

        col1.image(
            img, caption="Original Image",
            use_container_width=True
        )

        col2.image(
            decoded, caption="Compressed Image",
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Raw Size", f"{raw_size:.2f} KB")
        col2.metric("Compressed Size", f"{compressed_size:.2f} KB")
        col3.metric("Compression Ratio", f"{ratio:.2f}x")

        col1, col2, col3 = st.columns(3)

        col1.metric("Size Reduction", f"{reduction:.2f}%")
        col2.metric("PSNR", f"{psnr:.2f} dB")
        col3.metric("SSIM", f"{ssim:.4f}")

        results = []

        for q in [10, 20, 40, 60, 80, 100]:

            _, buffer = cv2.imencode(
                ".jpg", img,
                [cv2.IMWRITE_JPEG_QUALITY, q]
            )

            results.append([q, buffer.nbytes / 1024])

        compression = pd.DataFrame(
            results,
            columns=["Quality", "Size (KB)"]
        )

        st.subheader("JPEG Quality vs File Size")

        st.line_chart(
            compression.set_index("Quality")
        )

        st.download_button(
            "Download Compressed Image",
            encoded.tobytes(),
            "compressed_ct.jpg",
            "image/jpeg"
        )

elif page == "🔍 Segmentation and Edge Detection":

    st.header("🔍 Segmentation and Edge Detection")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]
        blur = cv2.GaussianBlur(img, (5, 5), 0)

        method = st.selectbox(
            "Select Technique",
            [
                "Otsu Thresholding",
                "Adaptive Thresholding",
                "Canny Edge Detection",
                "Sobel Edge Detection",
                "Region-Based Segmentation"
            ]
        )

        if method == "Otsu Thresholding":

            threshold, output = cv2.threshold(
                blur, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            st.metric("Otsu Threshold", f"{threshold:.0f}")

        elif method == "Adaptive Thresholding":

            block = st.select_slider(
                "Block Size", [3, 5, 7, 11, 15, 21, 31],
                value=11
            )

            c = st.slider("Constant C", 0, 20, 2)

            output = cv2.adaptiveThreshold(
                blur, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, block, c
            )

        elif method == "Canny Edge Detection":

            low, high = st.slider(
                "Threshold Range", 0, 255, (50, 150)
            )

            output = cv2.Canny(blur, low, high)

        elif method == "Sobel Edge Detection":

            sx = cv2.Sobel(blur, cv2.CV_64F, 1, 0)
            sy = cv2.Sobel(blur, cv2.CV_64F, 0, 1)

            output = cv2.normalize(
                cv2.magnitude(sx, sy),
                None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)

        else:

            _, binary = cv2.threshold(
                blur, 0, 255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            kernel = np.ones((3, 3), np.uint8)

            cleaned = cv2.morphologyEx(
                binary, cv2.MORPH_OPEN, kernel
            )

            count, labels, stats, centers = (
                cv2.connectedComponentsWithStats(cleaned)
            )

            mask = np.zeros_like(img)

            if count > 1:
                largest = 1 + np.argmax(
                    stats[1:, cv2.CC_STAT_AREA]
                )
                mask[labels == largest] = 255

            output = cv2.bitwise_and(img, img, mask=mask)

            st.metric("Connected Regions", count - 1)

            st.caption(
                "Largest foreground region, not a validated kidney mask."
            )

        col1, col2 = st.columns(2)

        col1.image(img, caption="Original CT",
                   use_container_width=True)

        col2.image(output, caption=method,
                   use_container_width=True)

        st.metric(
            "Nonzero Output Pixels",
            f"{np.count_nonzero(output):,}"
        )

        _, encoded = cv2.imencode(".png", output)

        st.download_button(
            "Download Segmentation",
            encoded.tobytes(),
            "segmentation.png",
            "image/png"
        )

elif page == "🧩 Morphological Operations":

    st.header("🧩 Morphological Image Processing")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]

        _, binary = cv2.threshold(
            img, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        size = st.select_slider(
            "Kernel Size", [3, 5, 7, 9, 11], value=3
        )

        iterations = st.slider("Iterations", 1, 5, 1)

        shape = st.selectbox(
            "Kernel Shape",
            ["Rectangle", "Ellipse", "Cross"]
        )

        shapes = {
            "Rectangle": cv2.MORPH_RECT,
            "Ellipse": cv2.MORPH_ELLIPSE,
            "Cross": cv2.MORPH_CROSS
        }

        kernel = cv2.getStructuringElement(
            shapes[shape], (size, size)
        )

        operations = {
            "Original Binary": binary,
            "Erosion": cv2.erode(
                binary, kernel, iterations=iterations
            ),
            "Dilation": cv2.dilate(
                binary, kernel, iterations=iterations
            ),
            "Opening": cv2.morphologyEx(
                binary, cv2.MORPH_OPEN, kernel,
                iterations=iterations
            ),
            "Closing": cv2.morphologyEx(
                binary, cv2.MORPH_CLOSE, kernel,
                iterations=iterations
            ),
            "Morphological Gradient": cv2.morphologyEx(
                binary, cv2.MORPH_GRADIENT, kernel,
                iterations=iterations
            )
        }

        columns = st.columns(3)

        for i, (name, image) in enumerate(operations.items()):

            columns[i % 3].image(
                image,
                caption=name,
                use_container_width=True
            )

        statistics = pd.DataFrame({
            "Operation": list(operations.keys()),
            "Foreground Pixels": [
                np.count_nonzero(x)
                for x in operations.values()
            ]
        })

        st.subheader("Morphological Analysis")

        st.dataframe(statistics, hide_index=True)

        st.bar_chart(
            statistics.set_index("Operation")
        )

elif page == "🧬 Feature Extraction":

    from features import extract_features, feature_names

    st.header("🧬 Digital Image Feature Extraction")

    if "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]

        features = extract_features(img)

        st.image(img, caption="Input CT Scan", width=300)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Features", 15)
        col2.metric("Texture Features", 6)
        col3.metric("Shape Features", 4)

        feature_table = pd.DataFrame({
            "Feature": feature_names,
            "Value": features
        })

        feature_table["Type"] = (
            ["Intensity"] * 4 +
            ["GLCM Texture"] * 6 +
            ["Shape"] * 4 +
            ["Edge"] 
        )

        st.subheader("Extracted Feature Vector")

        st.dataframe(
            feature_table.round(5),
            hide_index=True,
            use_container_width=True
        )

        st.subheader("GLCM Texture Analysis")

        texture = feature_table[
            feature_table["Type"] == "GLCM Texture"
        ]

        st.bar_chart(texture.set_index("Feature")["Value"])

        st.download_button(
            "Download Extracted Features",
            feature_table.to_csv(index=False),
            "extracted_features.csv",
            "text/csv"
        )

elif page == "🧠 AI Kidney Classification":

    from features import extract_features, feature_names
    import time

    st.header("🧠 AI-Based Kidney CT Classification")

    st.info("Academic research only. Not for clinical diagnosis.")

    @st.cache_resource
    def load_classifier():
        return joblib.load(BASE / "Kidney_CT_Model.pkl")

    if not model_ready:
        st.error("Trained model file not found.")

    elif "image" not in st.session_state:
        st.warning("Upload a CT scan first.")

    else:
        img = st.session_state["image"]

        st.image(img, caption="Input CT Scan", width=300)

        if st.button("Run AI Classification", type="primary"):

            model = load_classifier()

            start = time.perf_counter()

            features = extract_features(img)

            input_df = pd.DataFrame(
                [features], columns=feature_names
            )

            prediction = model.predict(input_df)[0]

            probabilities = model.predict_proba(input_df)[0]

            elapsed = time.perf_counter() - start

            st.session_state["prediction_result"] = {
                "prediction": prediction,
                "probabilities": probabilities,
                "classes": model.classes_,
                "elapsed": elapsed,
                "features": features,
                "filename": st.session_state.get("filename")
            }

        result = st.session_state.get("prediction_result")

        if result and result["filename"] == st.session_state.get("filename"):

            st.subheader("Classification Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Class", result["prediction"]
            )

            col2.metric(
                "Model Score",
                f'{max(result["probabilities"]) * 100:.2f}%'
            )

            col3.metric(
                "Execution Time",
                f'{result["elapsed"]:.3f} sec'
            )

            st.subheader("Class Probability Distribution")

            for label, probability in zip(
                result["classes"],
                result["probabilities"]
            ):

                st.write(f"{label}: {probability * 100:.2f}%")

                st.progress(float(probability))

            report = pd.DataFrame(
                [result["features"]],
                columns=feature_names
            )

            report["Prediction"] = result["prediction"]

            for label, probability in zip(
                result["classes"],
                result["probabilities"]
            ):
                report[f"{label}_Score"] = probability

            st.download_button(
                "Download Prediction Report",
                report.to_csv(index=False),
                "prediction_report.csv",
                "text/csv"
            )

            st.caption(
                "Uncalibrated model scores. "
                "Patient-wise validation remains pending."
            )

elif page == "🏅 Model Training Summary":

    st.header("🏅 Machine Learning Training Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Algorithms", 3)
    col2.metric("Training Split", "80%")
    col3.metric("Testing Split", "20%")
    col4.metric("Selected Features", 12)

    st.subheader("Training Pipeline")

    st.code("""
CT Image Dataset
        ↓
Grayscale Conversion and Resizing
        ↓
15 Digital Image Features
        ↓
Exact Duplicate Removal
        ↓
Train-Test Split
        ↓
SelectKBest Feature Selection
        ↓
Machine Learning Training
        ↓
Model Evaluation
        ↓
Best Model Export
""", language="text")

    models = [
        (
            "Logistic Regression",
            "Linear classification with feature scaling",
            "Balanced class weights"
        ),
        (
            "Random Forest",
            "Ensemble of decision trees",
            "200 estimators, balanced class weights"
        ),
        (
            "Support Vector Machine",
            "Nonlinear classification using RBF kernel",
            "Feature scaling and balanced class weights"
        )
    ]

    columns = st.columns(3)

    for col, (name, description, parameters) in zip(columns, models):

        with col:
            st.subheader(name)
            st.write(description)
            st.caption(parameters)

    st.subheader("Training Performance")

    if not comparison.empty:

        st.dataframe(comparison.round(4), hide_index=True)

        st.bar_chart(
            comparison.set_index("Model")["Training Time (s)"]
        )

        best = comparison.loc[comparison["Accuracy"].idxmax()]

        st.success(
            f'Best Performing Model: {best["Model"]}'
        )

    st.caption(
        "This page displays previously completed training experiments."
    )

elif page == "📉 Model Evaluation":

    st.header("📉 Machine Learning Model Evaluation")

    if comparison.empty:

        st.error("Model comparison results not found.")

    else:

        best = comparison.loc[comparison["Accuracy"].idxmax()]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f'{best["Accuracy"]*100:.2f}%')
        col2.metric("Precision", f'{best["Precision"]*100:.2f}%')
        col3.metric("Recall", f'{best["Recall"]*100:.2f}%')
        col4.metric("F1 Score", f'{best["F1 Score"]*100:.2f}%')

        st.subheader("Algorithm Performance Comparison")

        st.bar_chart(
            comparison.set_index("Model")[
                ["Accuracy", "Precision", "Recall", "F1 Score"]
            ] * 100
        )

        st.dataframe(comparison.round(4), hide_index=True)

        st.subheader("Confusion Matrix")

        matrices = {
            "Logistic Regression": np.array([
                [455, 42, 72, 88],
                [49, 565, 204, 182],
                [36, 45, 148, 43],
                [91, 86, 37, 243]
            ]),
            "Random Forest": np.array([
                [654, 0, 2, 1],
                [0, 1000, 0, 0],
                [1, 2, 269, 0],
                [3, 0, 1, 453]
            ]),
            "Support Vector Machine": np.array([
                [596, 4, 43, 14],
                [35, 819, 83, 63],
                [22, 18, 224, 8],
                [48, 26, 15, 368]
            ])
        }

        selected = st.selectbox(
            "Select Algorithm",
            list(matrices.keys()),
            index=1
        )

        matrix = matrices[selected]

        classes = ["Cyst", "Normal", "Stone", "Tumor"]

        fig, ax = plt.subplots(figsize=(7, 5))

        heatmap = ax.imshow(matrix, cmap="Blues")

        ax.set_xticks(range(4), classes)
        ax.set_yticks(range(4), classes)

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title(selected)

        for i in range(4):
            for j in range(4):
                ax.text(
                    j, i, matrix[i, j],
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > matrix.max()/2
                    else "black"
                )

        fig.colorbar(heatmap)

        st.pyplot(fig)
        plt.close(fig)

        correct = np.trace(matrix)
        total = matrix.sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Correct Predictions", int(correct))
        col2.metric("Incorrect Predictions", int(total-correct))
        col3.metric("Test Samples", int(total))

        st.subheader("Random Forest Feature Importance")

        if not importance.empty:

            st.bar_chart(
                importance.sort_values(
                    "Importance", ascending=False
                ).set_index("Feature")["Importance"],
                horizontal=True
            )

        st.warning(
            "Evaluation uses an image-level split. "
            "Patient-level validation is required to assess "
            "generalization to unseen patients."
        )

elif page == "📉 Model Evaluation":

    st.header("📉 Machine Learning Model Evaluation")

    if comparison.empty:

        st.error("Model comparison results not found.")

    else:

        best = comparison.loc[comparison["Accuracy"].idxmax()]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f'{best["Accuracy"]*100:.2f}%')
        col2.metric("Precision", f'{best["Precision"]*100:.2f}%')
        col3.metric("Recall", f'{best["Recall"]*100:.2f}%')
        col4.metric("F1 Score", f'{best["F1 Score"]*100:.2f}%')

        st.subheader("Algorithm Performance Comparison")

        st.bar_chart(
            comparison.set_index("Model")[
                ["Accuracy", "Precision", "Recall", "F1 Score"]
            ] * 100
        )

        st.dataframe(comparison.round(4), hide_index=True)

        st.subheader("Confusion Matrix")

        matrices = {
            "Logistic Regression": np.array([
                [455, 42, 72, 88],
                [49, 565, 204, 182],
                [36, 45, 148, 43],
                [91, 86, 37, 243]
            ]),
            "Random Forest": np.array([
                [654, 0, 2, 1],
                [0, 1000, 0, 0],
                [1, 2, 269, 0],
                [3, 0, 1, 453]
            ]),
            "Support Vector Machine": np.array([
                [596, 4, 43, 14],
                [35, 819, 83, 63],
                [22, 18, 224, 8],
                [48, 26, 15, 368]
            ])
        }

        selected = st.selectbox(
            "Select Algorithm",
            list(matrices.keys()),
            index=1
        )

        matrix = matrices[selected]

        classes = ["Cyst", "Normal", "Stone", "Tumor"]

        fig, ax = plt.subplots(figsize=(7, 5))

        heatmap = ax.imshow(matrix, cmap="Blues")

        ax.set_xticks(range(4), classes)
        ax.set_yticks(range(4), classes)

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title(selected)

        for i in range(4):
            for j in range(4):
                ax.text(
                    j, i, matrix[i, j],
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > matrix.max()/2
                    else "black"
                )

        fig.colorbar(heatmap)

        st.pyplot(fig)
        plt.close(fig)

        correct = np.trace(matrix)
        total = matrix.sum()

        col1, col2, col3 = st.columns(3)

        col1.metric("Correct Predictions", int(correct))
        col2.metric("Incorrect Predictions", int(total-correct))
        col3.metric("Test Samples", int(total))

        st.subheader("Random Forest Feature Importance")

        if not importance.empty:

            st.bar_chart(
                importance.sort_values(
                    "Importance", ascending=False
                ).set_index("Feature")["Importance"],
                horizontal=True
            )

        st.warning(
            "Evaluation uses an image-level split. "
            "Patient-level validation is required to assess "
            "generalization to unseen patients."
        )

elif page == "📄 Results and Reports":

    import io
    import zipfile

    st.header("📄 Results and Reports")

    reports = {
        "Extracted Feature Dataset": "Kidney_CT_Features.csv",
        "Model Comparison": "Model_Comparison.csv",
        "Feature Importance": "Feature_Importance.csv",
        "Image Quality Analysis": "Image_Quality.csv",
        "Compression Analysis": "Compression_Results.csv"
    }

    available = [
        filename for filename in reports.values()
        if (BASE / filename).exists()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Available Reports", len(available))
    col2.metric("Dataset Records", f"{len(dataset):,}")
    col3.metric("ML Algorithms", len(comparison))

    st.subheader("Experimental Results")

    archive = io.BytesIO()

    with zipfile.ZipFile(
        archive, "w", zipfile.ZIP_DEFLATED
    ) as zip_file:

        for title, filename in reports.items():

            file_path = BASE / filename

            if file_path.exists():

                with st.expander(title):

                    data = pd.read_csv(file_path)

                    st.dataframe(
                        data.head(100),
                        hide_index=True,
                        use_container_width=True
                    )

                    st.download_button(
                        f"Download {title}",
                        file_path.read_bytes(),
                        filename,
                        "text/csv",
                        key=filename
                    )

                zip_file.write(
                    file_path, arcname=filename
                )

            else:
                st.warning(f"{filename} not found")

    st.divider()

    st.subheader("Download Complete Results")

    st.download_button(
        "Download All Reports as ZIP",
        archive.getvalue(),
        "KidneyScan_AI_Reports.zip",
        "application/zip",
        type="primary",
        disabled=not available
    )

    if not comparison.empty:

        best = comparison.loc[
            comparison["Accuracy"].idxmax()
        ]

        st.subheader("Best Model Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("Best Model", best["Model"])
        col2.metric("Accuracy", f'{best["Accuracy"]*100:.2f}%')
        col3.metric("F1 Score", f'{best["F1 Score"]*100:.2f}%')

    st.caption("Academic research results only.")


elif page == "ℹ️ About the Project":

    st.markdown("""
    <div class="hero">
        <span class="tag">M.TECH DATA SCIENCE</span>
        <h1>🩻 KidneyScan AI</h1>
        <p>AI-Based Kidney CT Scan Analysis and Classification System</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🎓 Student Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Name:** Suresh Krishna")
        st.write("**Roll Number:** 20262DSC0016")
        st.write("**Programme:** M.Tech Data Science")

    with col2:
        st.write("**University:** Presidency University")
        st.write("**Location:** Bengaluru")
        st.write("**Subject:** DSC4019 - Digital Image Processing")

    st.divider()

    st.subheader("🎯 Project Objective")

    st.write(
        "To develop an integrated digital image processing "
        "and machine learning system for kidney CT image "
        "analysis and multiclass classification."
    )

    st.subheader("Target Classes")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Class 01", "Cyst")
    col2.metric("Class 02", "Normal")
    col3.metric("Class 03", "Stone")
    col4.metric("Class 04", "Tumor")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Digital Image Processing")

        st.markdown("""
        - Image preprocessing
        - Histogram equalization
        - CLAHE
        - Spatial filtering
        - Fourier transformation
        - Image compression
        - Thresholding
        - Edge detection
        - Morphological operations
        - GLCM feature extraction
        """)

    with col2:

        st.subheader("Technology Stack")

        st.markdown("""
        - Python
        - OpenCV
        - NumPy
        - Pandas
        - Scikit-learn
        - Scikit-image
        - Matplotlib
        - Streamlit
        - Joblib
        """)

    st.subheader("Machine Learning Algorithms")

    col1, col2, col3 = st.columns(3)

    col1.info("Logistic Regression")
    col2.info("Random Forest")
    col3.info("Support Vector Machine")

    st.subheader("Future Scope")

    st.markdown("""
    - Deep learning integration
    - Explainable AI
    - DICOM image support
    - Anatomical kidney segmentation
    - Patient-level validation
    - External dataset evaluation
    """)

    st.subheader("Dataset Source")

    st.markdown(
        "[Kaggle Kidney CT Dataset]"
        "(https://www.kaggle.com/datasets/nazmul0087/"
        "ct-kidney-dataset-normal-cyst-tumor-and-stone)"
    )

    st.warning(
        "Academic research prototype. "
        "Not intended for clinical diagnosis."
    )

    st.divider()

    st.caption(
        "Developed by Suresh Krishna | KidneyScan AI | 2026"
    )
