import os
import shutil
import json

def clean_session():
    folders_to_clean = ["models", "calibration_data"]
    
    print("--- EMG Session Cleanup ---")
    
    for folder in folders_to_clean:
        if os.path.exists(folder):
            print(f"Cleaning {folder}...")
            # Remove all files in the folder but keep the folder itself
            for filename in os.listdir(folder):
                file_path = os.path.join(folder, filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                except Exception as e:
                    print(f'Failed to delete {file_path}. Reason: {e}')
        else:
            print(f"Folder {folder} does not exist, skipping.")

    # Reset gesture_config.json if it exists
    config_path = "gesture_config.json"
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
            
            if config.get("use_user_model"):
                print(f"Resetting {config_path}: use_user_model = false")
                config["use_user_model"] = False
                with open(config_path, "w") as f:
                    json.dump(config, f, indent=2)
        except Exception as e:
            print(f"Failed to update {config_path}. Reason: {e}")

    print("\nCleanup complete. All training artifacts and calibration data removed.")

if __name__ == "__main__":
    clean_session()
