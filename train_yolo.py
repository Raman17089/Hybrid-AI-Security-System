from ultralytics import YOLO

def main():
    print("--- PHASE 3: TRAINING YOLOv8 MODEL ---")
    model = YOLO('yolov8s-cls.pt')
    
    # Train the model on the 80% Train and 10% Val sets
    model.train(data=r"D:\Security_Project\dataset_final", epochs=120, imgsz=112, batch=16, plots=True)
    
    # Test the model on the 10% hidden Test set
    print("\nEvaluating on hidden Test Set...")
    model.val(data=r"D:\Security_Project\dataset_final", split='test', name='test')
    print(r"✅ Model saved to: D:\Security_Project\runs\classify\train\weights\best.pt")

if __name__ == '__main__':
    main()