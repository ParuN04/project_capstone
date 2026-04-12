import pandas as pd
import hashlib

from blockchain.merkle_tree import (
    build_merkle_tree,
    get_merkle_root,
    get_proof,
    verify_proof
)

from blockchain.store_on_chain import get_root_from_chain


#def hash_row(row):
 #   data = f"{row['User_ID']}-{row['Risk_Score']}-{row['Reasons']}"
  #  return hashlib.sha256(data.encode()).hexdigest()


def hash_row(row):
    data = f"{int(row['User_ID'])}-{float(row['Risk_Score'])}-{row['Reasons']}-{bool(row['Suspicious'])}"
    return hashlib.sha256(data.encode()).hexdigest()

def verify_user(user_id):
    try:
        df = pd.read_csv("datasets/audit_snapshot.csv")

        df = df.sort_values(by="User_ID").reset_index(drop=True)

        hashes = [hash_row(row) for _, row in df.iterrows()]

        tree = build_merkle_tree(hashes)
        local_root = get_merkle_root(tree)

        print("Local root:", local_root)

        chain_root = get_root_from_chain()

        if not chain_root:
            print("Could not fetch root from blockchain")
            return None

        print("Chain root:", chain_root)

        user_index = df.index[df["User_ID"] == user_id].tolist()

        if not user_index:
            print("User not found")
            return None

        idx = user_index[0]

        proof = get_proof(tree, idx)

        valid = verify_proof(hashes[idx], proof, chain_root)

        print("\nUser:", user_id)
        print("Proof:", proof)
        print("Valid:", valid)

        return valid

    except Exception as e:
        print("❌ Verification error:", e)
        return None
    
#def verify_system():
 #   try:
  #      with open("datasets/merkle_root.txt", "r") as f:
   #         local_root = f.read().strip()

    #    chain_root = get_root_from_chain()

     #   print("Local root:", local_root)
      #  print("Chain root:", chain_root)

       # return local_root == chain_root

    #except Exception as e:
     #   print("Verification error:", e)
      #  return False    

def verify_system(df=None, return_roots=False):

    try:
        # -----------------------------
        # LOAD DATA (IF NOT PROVIDED)
        # -----------------------------
        if df is None:
            df = pd.read_csv("datasets/audit_results.csv")

        # -----------------------------
        # CLEAN DATA (CRITICAL)
        # -----------------------------
        df.columns = df.columns.str.strip()

        df["User_ID"] = pd.to_numeric(df["User_ID"], errors="coerce").fillna(0).astype(int)
        df["Risk_Score"] = pd.to_numeric(df["Risk_Score"], errors="coerce").fillna(0.0)
        df["Reasons"] = df["Reasons"].astype(str)
        df["Suspicious"] = df["Suspicious"].astype(str).str.lower() == "true"

        # -----------------------------
        # FIX ORDER (VERY IMPORTANT)
        # -----------------------------
        df = df.sort_values(by="User_ID").reset_index(drop=True)

        # -----------------------------
        # HASH ALL ROWS
        # -----------------------------
        hashes = [hash_row(row) for _, row in df.iterrows()]

        # -----------------------------
        # BUILD MERKLE TREE
        # -----------------------------
        tree = build_merkle_tree(hashes)
        local_root = get_merkle_root(tree)

        # -----------------------------
        # GET BLOCKCHAIN ROOT
        # -----------------------------
        chain_root = get_root_from_chain()

        # -----------------------------
        # RETURN MODES
        # -----------------------------
        is_valid = (local_root == chain_root)

        if return_roots:
            return is_valid, local_root, chain_root

        return is_valid

    except Exception as e:
        print("Verification Error:", e)

        if return_roots:
            return False, None, None

        return False