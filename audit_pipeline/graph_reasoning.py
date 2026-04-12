import networkx as nx


def build_user_graph(df):

    G = nx.Graph()

    for _, row in df.iterrows():

        user = int(row["User_ID"])
        modifier = int(row["Last_Modified_By"])

        G.add_node(user)

        # link modifier relationships
        if modifier != user:
            G.add_edge(user, modifier)

    return G

def detect_suspicious_clusters(G, suspicious_users):

    clusters = []

    components = nx.connected_components(G)

    for comp in components:

        comp = set(comp)

        flagged = comp.intersection(suspicious_users)

        if len(flagged) >= 2:
            clusters.append(comp)

    return clusters