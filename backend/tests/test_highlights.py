import asyncio
import pytest
from backend.routes import highlights as h

TITLE = "New England Patriots vs. Kansas City Chiefs Game Highlights | 2026 NFL Season Week 15"
VIDEO = dict(video_id="twapPFezhe0", title=TITLE, channel_id=h.CHANNEL, embeddable=True)

def test_exact_match_and_season_week():
    assert h.matching(TITLE, 'NE','KC',2026,15)
    assert h.matching(TITLE, 'KC','NE',2026,15)
    assert not h.matching(TITLE,'NE','KC',2026,1)
    assert not h.matching(TITLE,'NE','KC',2025,15)
    assert not h.matching(TITLE,'NYJ','KC',2026,15)
    assert not h.matching("Patriots vs Chiefs Week 15 INSANE Ending",'NE','KC',2026,15)

def test_matchup_only_and_valid_provider(monkeypatch):
    async def cat():
        return [VIDEO, {**VIDEO, 'channel_id':'other'}, {**VIDEO, 'video_id':'../../bad'}, {**VIDEO,'title': TITLE.replace('Week 15','Week 16')}], 'ready'
    monkeypatch.setattr(h,'catalog',cat)
    result=asyncio.run(h.matchup_highlights(2026,15,'NE','KC'))
    assert result['videos']==[dict(video_id=VIDEO['video_id'],title=TITLE,embeddable=True)]
    with pytest.raises(h.HTTPException):
        asyncio.run(h.matchup_highlights(2026,15,'KC','KC'))

def test_catalog_cache_and_provider_failure(monkeypatch):
    async def run():
        monkeypatch.setenv('YOUTUBE_API_KEY','test-key')
        monkeypatch.setattr(h,'CATALOG',dict(videos=[],until=0,loaded=0,ok=False))
        monkeypatch.setattr(h,'LOCK',asyncio.Lock())
        calls=[]
        async def load(key):
            calls.append(key)
            return [VIDEO]
        monkeypatch.setattr(h,'load_catalog',load)
        assert await h.catalog()==([VIDEO],'ready')
        assert await h.catalog()==([VIDEO],'ready')
        assert len(calls)==1
        async def fail(key):
            raise TimeoutError()
        monkeypatch.setattr(h,'load_catalog',fail)
        h.CATALOG['until']=0
        assert await h.catalog()==([VIDEO],'cached')
    asyncio.run(run())

def test_seed_fallback_no_key(monkeypatch):
    monkeypatch.delenv('YOUTUBE_API_KEY',raising=False)
    monkeypatch.setattr(h,'seed_catalog',lambda:[VIDEO])
    assert asyncio.run(h.catalog())==([VIDEO],'cached')


def test_primary_recap_prefers_embeddable_and_rejects_other_games(monkeypatch):
    async def cat():
        return [{**VIDEO, 'video_id':'abcdefghijk', 'embeddable':False}, VIDEO,
                {**VIDEO, 'title':TITLE.replace('Week 15','Week 16')}], 'ready'
    monkeypatch.setattr(h, 'catalog', cat)
    assert asyncio.run(h.matchup_highlights(2026,15,'NE','KC'))['videos'] == [dict(video_id=VIDEO['video_id'],title=TITLE,embeddable=True)]
    assert asyncio.run(h.matchup_highlights(2026,15,'NYJ','KC'))['videos'] == []
