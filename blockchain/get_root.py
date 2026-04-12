from web3 import Web3
import json
import os
from dotenv import load_dotenv

load_dotenv()

RPC_URL = os.getenv("RPC_URL")
CONTRACT_ADDRESS = os.getenv("CONTRACT_ADDRESS")

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

abi_path = os.path.join(base_dir, "audit_pipeline", "contract_abi.json")

with open(abi_path) as f:
    abi = json.load(f)

w3 = Web3(Web3.HTTPProvider(RPC_URL))
contract = w3.eth.contract(address=CONTRACT_ADDRESS, abi=abi)

def get_root_from_chain():
    return contract.functions.getRoot().call()