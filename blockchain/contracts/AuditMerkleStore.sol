// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract AuditMerkleStore {

    string public lastMerkleRoot;

    event RootStored(string root);

    function storeRoot(string memory root) public {
        lastMerkleRoot = root;
        emit RootStored(root);
    }

    function getRoot() public view returns(string memory){
        return lastMerkleRoot;
    }
}