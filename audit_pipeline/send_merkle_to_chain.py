from web3 import Web3
import json

from contract_info import CONTRACT_ADDRESS


RPC_URL = "https://rpc-amoy.polygon.technology"

PRIVATE_KEY = "2083c324a6d204b0dfb684c606e01873b60c76c45eb7353c344a5e492fe88148"

ACCOUNT = Web3.to_checksum_address("0x40D9EB40aB8F80D8526bE7A1a0CEaD0315592688")


# connect to blockchain
w3 = Web3(Web3.HTTPProvider(RPC_URL))

print("Connected:", w3.is_connected())


# load ABI
with open("audit_pipeline/contract_abi.json") as f:
    abi = json.load(f)


contract = w3.eth.contract(
    address=Web3.to_checksum_address(CONTRACT_ADDRESS),
    abi=abi
)


# example merkle root (replace with real one later)
MERKLE_ROOT = "0x1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"


nonce = w3.eth.get_transaction_count(ACCOUNT)

tx = contract.functions.storeRoot(MERKLE_ROOT).build_transaction({
    "from": ACCOUNT,
    "nonce": nonce,
    "gas": 200000,
    "gasPrice": w3.to_wei("30", "gwei")
})


signed_tx = w3.eth.account.sign_transaction(tx, PRIVATE_KEY)

tx_hash = w3.eth.send_raw_transaction(signed_tx.raw_transaction)

print("Transaction sent:", w3.to_hex(tx_hash))