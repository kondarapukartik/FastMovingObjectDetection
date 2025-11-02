import streamlit as st
from ultralytics import YOLO
import os
import tempfile
import time
import shutil

# --- Configuration ---
MODEL_PATH = "models/best.pt"

# --- Streamlit Page Setup ---
st.set_page_config(
    page_title="Fast Object Detection Demo",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🚀 High-Speed Object Detection and Tracking (YOLO)")
st.caption("Prototype for fast-moving object detection and movement tracing using the custom-trained model.")

# --- Helper Functions ---

@st.cache_resource
def load_model(path):
    """Caches and loads the YOLO model to prevent reloading on every rerun."""
    try:
        model = YOLO(path)
        return model
    except Exception as e:
        st.error(f"Failed to load model from {path}. Error: {e}")
        st.stop()

def get_latest_file_path(directory):
    """Finds the path of the latest output file (image or video) inside the run directory."""
    try:
        # Assumes ultralytics saves to 'runs/detect/predictX'
        predict_dirs = [d for d in os.listdir(directory) if d.startswith('predict')]
        if not predict_dirs:
            return None
        
        # Get the latest 'predictX' folder (where X is the highest number)
        # Filters are used to ensure we only look at folders created by runs
        latest_dir = sorted(predict_dirs, key=lambda x: int(x.replace('predict', '') or 0), reverse=True)[0]
        full_path = os.path.join(directory, latest_dir)

        # Get the actual output file 
        files = [os.path.join(full_path, f) for f in os.listdir(full_path) if not f.startswith('.')]
        if files:
            # Return the first found file (which is the result)
            return files[0]
        return None
        
    except Exception as e:
        st.error(f"Error finding latest output file: {e}")
        return None

# --- Sidebar Configuration ---
st.sidebar.header("Model Configuration")

# Check if model file exists
if not os.path.exists(MODEL_PATH):
    st.sidebar.error(f"Model file '{MODEL_PATH}' not found. Please place it in the same folder.")
    st.stop()

# Load the model
model = load_model(MODEL_PATH)
st.sidebar.success(f"Model: {MODEL_PATH} loaded successfully.")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.25,
    step=0.05,
    help="Minimum probability score to consider a detection valid."
)

# --- New: Tracking Parameters ---
st.sidebar.markdown("---")
st.sidebar.header("Movement Tracing (Video Only)")
tracker_algorithm = st.sidebar.selectbox(
    "Tracking Algorithm",
    ("Bytetrack", "BoT-SORT"),
    help="Choose the algorithm used for object tracing (assigning IDs and plotting movement). Bytetrack is generally faster."
)
# Convert selection to the .yaml config file path required by ultralytics
tracker_config = f'{tracker_algorithm.lower().replace("-", "")}.yaml'


# --- Main Application Logic ---

uploaded_file = st.file_uploader(
    "Upload an Image or Video", 
    type=['jpg', 'jpeg', 'png', 'mp4', 'mov', 'avi'],
    help="Select an image or video file for object detection."
)

if uploaded_file is not None:
    # Use tabs for a clean presentation
    tab1, tab2 = st.tabs(["Input Preview", "Detection Results"])
    
    with tab1:
        st.subheader("Input Media")
        
        # Determine if it's an image or video
        file_type = uploaded_file.type.split('/')[0]
        
        if file_type == 'image':
            st.image(uploaded_file, caption=f"Uploaded Image: {uploaded_file.name}", use_column_width=True)
        elif file_type == 'video':
            st.video(uploaded_file)
        else:
            st.warning("Unsupported file type detected.")

    with tab2:
        st.subheader("Annotated Output")
        
        # --- Detection Button and Execution ---
        if st.button("Run Object Detection", type="primary"):
            
            if file_type not in ['image', 'video']:
                st.error("Please upload a supported image or video file.")
            else:
                # 1. Create a temporary directory for safe file handling
                with tempfile.TemporaryDirectory() as temp_dir:
                    
                    # 2. Save the uploaded file to the temporary directory
                    temp_file_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(temp_file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    st.info(f"Processing input file... (Confidence: {confidence})")
                    
                    # 3. Run the model prediction/tracking
                    try:
                        # Clear old run directories to prevent confusion
                        run_dir = 'runs/detect'
                        if os.path.exists(run_dir):
                            # shutil.rmtree is important to prevent clutter
                            shutil.rmtree(run_dir, ignore_errors=True) 
                            
                        # Use a spinner for visual feedback
                        with st.spinner(f"Model running... {'Tracking' if file_type == 'video' else 'Detecting'} objects and generating output."):
                            
                            # Decide whether to run tracking or standard detection
                            if file_type == 'video':
                                # Use model.track() for movement tracing
                                st.markdown(f"**Tracing movement** using **{tracker_algorithm}** algorithm...")
                                results = model.track(
                                    source=temp_file_path,
                                    save=True,              # Save the output file
                                    conf=confidence,
                                    tracker=tracker_config, # Pass the selected tracker config
                                    project='runs/detect',
                                    name='predict',         # Specify the run name
                                    exist_ok=True,          # Overwrite the 'predict' folder if it exists
                                    verbose=False
                                )
                            else:
                                # Use model.predict() for static images
                                results = model.predict(
                                    source=temp_file_path,
                                    save=True,              # Save the output file
                                    conf=confidence,
                                    project='runs/detect',
                                    name='predict',         # Specify the run name
                                    exist_ok=True,          # Overwrite the 'predict' folder if it exists
                                    verbose=False
                                )

                        # 4. Locate and display the saved output file
                        output_path = get_latest_file_path(run_dir)
                        
                        if output_path and os.path.exists(output_path):
                            
                            st.success(f"✅ {'Tracing' if file_type == 'video' else 'Detection'} Complete!")
                            
                            # Display performance metrics - REMOVED delta_tooltip
                            st.metric(
                                label="Inference Time", 
                                value=f"{results[0].speed['inference']:.2f} ms"
                            )
                            
                            if file_type == 'image':
                                st.image(output_path, caption="Annotated Image with Bounding Boxes", use_column_width=True)
                            elif file_type == 'video':
                                # Streamlit requires byte data for video embedding
                                with open(output_path, 'rb') as video_file:
                                    video_bytes = video_file.read()
                                st.video(video_bytes)
                                
                            st.balloons() # Visual celebration
                        else:
                            st.error("Model ran, but could not locate the annotated output file.")
                            
                    except Exception as e:
                        st.error(f"An error occurred during model inference: {e}")

# Footer (optional but professional)
st.sidebar.markdown("---")
st.sidebar.info(
    "**Project Files:** Requires `best.pt` and the `ultralytics` library to run. Movement tracing is activated automatically for video files."
)
