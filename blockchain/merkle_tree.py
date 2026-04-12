import hashlib


def hash_data(data):
    return hashlib.sha256(data.encode()).hexdigest()


def build_merkle_tree(leaves):

    tree = []
    current_level = [hash_data(str(leaf)) for leaf in leaves]

    tree.append(current_level)

    while len(current_level) > 1:

        next_level = []

        for i in range(0, len(current_level), 2):

            left = current_level[i]
            right = current_level[i+1] if i+1 < len(current_level) else left

            combined = hash_data(left + right)
            next_level.append(combined)

        tree.append(next_level)
        current_level = next_level

    return tree


def get_merkle_root(tree):
    return tree[-1][0]


def get_proof(tree, index):
    proof = []

    for level in tree[:-1]:
        if index % 2 == 0:
            sibling_index = index + 1
            direction = "right"
        else:
            sibling_index = index - 1
            direction = "left"

        if sibling_index < len(level):
            proof.append((level[sibling_index], direction))

        index //= 2

    return proof

def verify_proof(leaf, proof, root):
    current = leaf

    for sibling, direction in proof:
        if direction == "left":
            combined = sibling + current
        else:
            combined = current + sibling

        current = hashlib.sha256(combined.encode()).hexdigest()

    return current == root