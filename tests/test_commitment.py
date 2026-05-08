from memory_relay.commitment import CommitmentFilter


class TestCommitmentFilter:
    def test_no_commitment_passes_through(self):
        cf = CommitmentFilter()
        response = "Python 的列表反转可以用 [::-1] 语法。"
        filtered, new_commitments = cf.filter(response, [])
        assert filtered == response
        assert new_commitments == []

    def test_empty_promise_removed(self):
        cf = CommitmentFilter()
        response = "好的，后面有问题随时问我，我帮你排查。代码已经改好了。"
        filtered, new_commitments = cf.filter(response, [])
        assert "我帮你排查" not in filtered
        assert "代码已经改好了" in filtered
        assert len(new_commitments) == 0

    def test_genuine_commitment_preserved(self):
        cf = CommitmentFilter()
        response = "这个bug的原因我需要查一下你的数据库配置才能确定。"
        filtered, new_commitments = cf.filter(response, [])
        assert "需要查" in filtered
        assert len(new_commitments) == 1
        assert "数据库配置" in new_commitments[0]

    def test_actionable_promise_kept_as_is(self):
        cf = CommitmentFilter()
        response = "你发我代码，我帮你跑一下看看报错信息。"
        filtered, new_commitments = cf.filter(response, [])
        assert "我帮你跑" in filtered
        assert len(new_commitments) == 1
