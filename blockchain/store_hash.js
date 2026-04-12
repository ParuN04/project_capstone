const Web3 = require("web3");
const fs = require("fs");

const web3 = new Web3("https://rpc-amoy.polygon.technology");

const privateKey = "2083c324a6d204b0dfb684c606e01873b60c76c45eb7353c344a5e492fe88148";
const account = web3.eth.accounts.privateKeyToAccount(privateKey);
web3.eth.accounts.wallet.add(account);

async function storeHash() {

    const merkleRoot = fs.readFileSync("../datasets/merkle_root.txt", "utf-8");

    const tx = {
        to: account.address, // self tx (cheap demo)
        value: "0",
        data: web3.utils.utf8ToHex(merkleRoot),
        gas: 100000
    };

    const signed = await web3.eth.accounts.signTransaction(tx, privateKey);

    const receipt = await web3.eth.sendSignedTransaction(signed.rawTransaction);

    console.log("Stored on blockchain:", receipt.transactionHash);
}

storeHash();