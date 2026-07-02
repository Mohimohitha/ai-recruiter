import os
import pandas as pd

def validate_file(file_path):
    print(f"Opening and testing file: {file_path}")
    
    # Check 1: File Existence
    if not os.path.exists(file_path):
        print("❌ Error: File does not exist at this path.")
        return
        
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"❌ Error: Cannot read file as CSV. Details: {e}")
        return

    # Check 2: Header Columns
    expected_columns = ["candidate_id", "rank", "score", "reasoning"]
    if list(df.columns) != expected_columns:
        print(f"❌ Error: Columns mismatch. Expected {expected_columns}, got {list(df.columns)}")
        return
    print("✅ Check 1 passed: Column headers look perfect.")

    # Check 3: Row Count Boundary
    if len(df) != 100:
        print(f"❌ Error: Row count boundary broken. Expected exactly 100 candidate rows, got {len(df)}")
        return
    print("✅ Check 2 passed: Contains exactly 100 candidate entries.")

    # Check 4: Unique Candidates
    if df["candidate_id"].nunique() != 100:
        print(f"❌ Error: Duplicate candidate IDs detected inside the rows.")
        return
    print("✅ Check 3 passed: All candidate records are completely unique.")

    # Check 5: Continuous Ranks
    if list(df["rank"]) != list(range(1, 101)):
        print("❌ Error: Rank order sequence is broken or not continuous from 1 to 100.")
        return
    print("✅ Check 4 passed: Ranks are continuous from 1 to 100.")

    # Check 6: Score Monotonicity (Descending order check)
    if not df["score"].is_monotonic_decreasing:
        print("❌ Error: Scores are not in descending monotonic sorted order.")
        return
    print("✅ Check 5 passed: Scores drop smoothly and monotonically.")

    # Check 7: Empty Data Tracking
    if df.isnull().values.any():
        print("❌ Error: Incomplete rows found. File contains empty values or missing cells.")
        return
    print("✅ Check 6 passed: Zero empty values. File data is completely full.")

    print("\n🎉 EXCELLENT! Your submission file passed all structural gateway checks successfully and is completely ready for the portal upload.")

if __name__ == "__main__":
    # Test your generated file
    validate_file("mohithayadav963_2241.csv")