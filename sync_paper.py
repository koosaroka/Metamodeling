import os
import shutil
import time
import codecs

# Paths
# CURRENT SESSION ID needs to be updated if session changes, 
# but for this session it is 8da29257-e802-4231-8b5c-e8682395d28d
ARTIFACT_PATH = r"C:\Users\user\.gemini\antigravity\brain\8da29257-e802-4231-8b5c-e8682395d28d\full_paper_draft.md"
WORKSPACE_PATH = r"c:\Users\user\Desktop\메타모델링\메타모델링 실습\CDE학회\좌표로 예측\full_paper_draft.md"

def get_mtime(path):
    try:
        return os.path.getmtime(path)
    except FileNotFoundError:
        return 0

def sync():
    if not os.path.exists(ARTIFACT_PATH):
        print(f"Artifact not found at {ARTIFACT_PATH}. Creating it from workspace.")
        shutil.copy2(WORKSPACE_PATH, ARTIFACT_PATH)
        return

    art_mtime = get_mtime(ARTIFACT_PATH)
    wrk_mtime = get_mtime(WORKSPACE_PATH)

    # Use a small epsilon for time comparison
    if art_mtime > wrk_mtime + 1:
        print(f"Artifact is newer ({time.ctime(art_mtime)}). Updating workspace...")
        shutil.copy2(ARTIFACT_PATH, WORKSPACE_PATH)
        print("Done.")
    elif wrk_mtime > art_mtime + 1:
        print(f"Workspace file is newer ({time.ctime(wrk_mtime)}). Updating artifact...")
        shutil.copy2(WORKSPACE_PATH, ARTIFACT_PATH)
        print("Done.")
    else:
        print("Both files are in sync.")

if __name__ == "__main__":
    sync()
