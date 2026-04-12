from web3 import Web3
import json
import os
from dotenv import load_dotenv

load_dotenv()

RPC_URL = os.getenv("RPC_URL")
PRIVATE_KEY = os.getenv("PRIVATE_KEY")
ACCOUNT = os.getenv("ACCOUNT")
CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS")

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
abi_path = os.path.join(base_dir, "audit_pipeline", "contract_abi.json")

with open(abi_path) as f:
    abi = json.load(f)

w3 = Web3(Web3.HTTPProvider(RPC_URL))

if not w3.is_connected():
    print("Blockchain connection failed")
else:
    print("Connected to blockchain")

ACCOUNT = w3.to_checksum_address(ACCOUNT)
CONTRACT_ADDRESS = w3.to_checksum_address(CONTRACT_ADDRESS)

contract = w3.eth.contract(address=CONTRACT_ADDRESS, abi=abi)

def store_root_on_chain(merkle_root):
    try:
        nonce = w3.eth.get_transaction_count(ACCOUNT)

        tx = contract.functions.storeRoot(merkle_root).build_transaction({
            'from': ACCOUNT,
            'nonce': nonce,
            'gas': 200000,
            'gasPrice': w3.to_wei('30', 'gwei'),
            'chainId': 80002   # Polygon Mumbai
        })

        signed_tx = w3.eth.account.sign_transaction(tx, PRIVATE_KEY)

        tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)

        print("Transaction sent:", tx_hash.hex())

        return tx_hash.hex()

    except Exception as e:
        print("Transaction failed:", e)
        return None

def get_root_from_chain():
    try:
        root = contract.functions.getRoot().call()

        print("Root from blockchain:", root)

        return root

    except Exception as e:
        print("Blockchain read failed:", e)
        return None