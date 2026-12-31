import unittest

from rid_gpt.oasst1 import build_conversations


def row(message_id, parent_id, role, text, *, tree="tree-a", rank=0, **overrides):
    value = {
        "message_id": message_id,
        "parent_id": parent_id,
        "message_tree_id": tree,
        "role": role,
        "text": text,
        "lang": "en",
        "deleted": False,
        "synthetic": False,
        "review_result": True,
        "tree_state": "ready_for_export",
        "rank": rank,
    }
    value.update(overrides)
    return value


class OASST1CurationTests(unittest.TestCase):
    def test_builds_longest_rank_preferred_path(self):
        rows = [
            row("u1", None, "prompter", "Question"),
            row("a1-short", "u1", "assistant", "Short", rank=1),
            row("a1", "u1", "assistant", "Answer", rank=0),
            row("u2", "a1", "prompter", "Follow-up"),
            row("a2", "u2", "assistant", "Follow-up answer"),
            row("a2-alt", "u2", "assistant", "Alternative", rank=1),
        ]
        records, stats = build_conversations(rows)
        self.assertEqual(len(records), 1)
        self.assertEqual(
            [message["content"] for message in records[0]["messages"]],
            ["Question", "Answer", "Follow-up", "Follow-up answer"],
        )
        self.assertEqual(stats["conversation_trees"], 1)

    def test_filters_non_english_deleted_synthetic_and_unreviewed(self):
        rows = [
            row("u1", None, "prompter", "Question"),
            row("a1", "u1", "assistant", "Answer"),
            row("u2", None, "prompter", "Deleted", tree="tree-b", deleted=True),
            row("a2", "u2", "assistant", "No answer", tree="tree-b"),
            row("u3", None, "prompter", "Synthetic", tree="tree-c", synthetic=True),
            row("a3", "u3", "assistant", "No answer", tree="tree-c"),
            row("u4", None, "prompter", "Unreviewed", tree="tree-d", review_result=False),
            row("a4", "u4", "assistant", "No answer", tree="tree-d"),
            row("u5", None, "prompter", "French", tree="tree-e", lang="fr"),
            row("a5", "u5", "assistant", "Pas anglais", tree="tree-e", lang="fr"),
        ]
        records, stats = build_conversations(rows)
        self.assertEqual(len(records), 1)
        self.assertEqual(stats["eligible_rows"], 5)

    def test_deduplicates_identical_conversation_paths(self):
        rows = [
            row("u1", None, "prompter", "Question", tree="tree-a"),
            row("a1", "u1", "assistant", "Answer", tree="tree-a"),
            row("u2", None, "prompter", "Question", tree="tree-b"),
            row("a2", "u2", "assistant", "Answer", tree="tree-b"),
        ]
        records, stats = build_conversations(rows)
        self.assertEqual(len(records), 1)
        self.assertEqual(stats["duplicate_conversations_removed"], 1)

    def test_ignores_orphaned_tree_without_root(self):
        rows = [row("a1", "missing-parent", "assistant", "Orphan")]
        records, _ = build_conversations(rows)
        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
