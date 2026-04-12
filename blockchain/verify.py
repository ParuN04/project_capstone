from blockchain.store_on_chain import get_root_from_chain

def verify_audit():
    try:
        # Read locally stored root
        with open("datasets/merkle_root.txt", "r") as f:
            local_root = f.read().strip()

        # Get root from blockchain
        chain_root = get_root_from_chain()

        print("Local root:", local_root)
        print("Chain root:", chain_root)

        return local_root == chain_root

    except Exception as e:
        print("Verification error:", e)
        return False