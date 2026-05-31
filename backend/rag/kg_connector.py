from typing import List, Dict, Optional
from neo4j import GraphDatabase


class KGConnector:
    def __init__(self, uri: str, user: str, password: str):
        self.uri = uri
        self.user = user
        self.password = password
        self._driver: Optional[GraphDatabase.driver] = None

    def connect(self):
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self):
        if self._driver:
            self._driver.close()
            self._driver = None

    def health_check(self) -> bool:
        if not self._driver:
            return False
        try:
            with self._driver.session() as session:
                session.run("RETURN 1")
            return True
        except Exception:
            return False

    def query(self, symptoms: List[str], max_depth: int = 2) -> Dict:
        if not symptoms:
            return {"nodes": [], "relations": []}
        if not self._driver:
            return {"nodes": [], "relations": []}

        query_str = """
        MATCH (s:Symptom)
        WHERE s.name IN $symptoms
        MATCH path = (s)-[*1..%d]-(related)
        RETURN s, path, related
        LIMIT 50
        """ % max_depth

        nodes = set()
        relations = []

        try:
            with self._driver.session() as session:
                results = session.run(query_str, symptoms=symptoms)
                for record in results:
                    symptom_node = record["s"]
                    nodes.add(
                        (symptom_node.get("name", ""), "Symptom")
                    )
                    related_node = record["related"]
                    nodes.add(
                        (
                            related_node.get("name", ""),
                            list(related_node.labels)[0]
                            if related_node.labels
                            else "Unknown",
                        )
                    )
        except Exception:
            pass

        return {
            "nodes": [{"name": n, "type": t} for n, t in nodes],
            "relations": relations,
        }
