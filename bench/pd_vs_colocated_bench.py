#!/usr/bin/env python3
"""Standardized mixed-workload benchmark comparing Colocated vs PD Disaggregated serving.

Scenarios:
  A. Cold Prefill Storm + Online Decode (bg: 2x ~33K cold prefill, fg: c=8 streaming decode 300 tok)
  B. Multi-Turn Agent + Background Cold Prefill (4 sessions x 4 turns ~16K + 1x ~33K cold prefill)
  C. Steady Shared-Prefix Decode Capacity (8K -> 256 tok at target concurrency)
"""
import argparse, asyncio, json, statistics, time, uuid, aiohttp


def pct(arr, p):
    if not arr:
        return 0.0
    return arr[min(len(arr) - 1, int(len(arr) * p))]


async def stream_chat(session, url, model, messages, max_tokens=256):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_t = None
    prev_t = None
    gaps = []
    chunks = 0
    usage = {}
    text_parts = []
    async with session.post(f"{url}/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning") or ""
            if not c and not r:
                continue
            if c:
                text_parts.append(c)
            now = time.perf_counter()
            if first_t is None:
                first_t = now
            else:
                gaps.append((now - prev_t) * 1000.0)
            prev_t = now
            chunks += 1
    ttft_ms = (first_t - t0) * 1000.0 if first_t else 0.0
    total_s = (prev_t - t0) if prev_t else 0.0
    gen_s = (prev_t - first_t) if (prev_t and first_t) else 0.0
    ctok = usage.get("completion_tokens", 0)
    ptok = usage.get("prompt_tokens", 0)
    return {
        "ttft_ms": ttft_ms,
        "total_s": total_s,
        "gen_s": gen_s,
        "ctok": ctok,
        "ptok": ptok,
        "chunks": chunks,
        "gaps": gaps,
        "text": "".join(text_parts)[:80] or "OK.",
    }


async def bg_cold_prefill_worker(session, url, model, stop_event, stats, repeats=2200):
    base = ("The quick brown fox jumps over the lazy dog in distributed inference benchmarking. " * repeats)
    idx = 0
    while not stop_event.is_set():
        idx += 1
        prompt = f"[bg-cold-{uuid.uuid4().hex}-{idx}] " + base
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1, "temperature": 0}
        t0 = time.perf_counter()
        try:
            async with session.post(f"{url}/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=180)) as resp:
                data = await resp.json()
                stats.append((time.perf_counter() - t0, data["usage"]["prompt_tokens"]))
        except Exception:
            pass
        await asyncio.sleep(0.05)


async def scenario_a(label, url, model):
    stop_event = asyncio.Event()
    bg_stats = []
    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=conn) as session:
        bg = [asyncio.create_task(bg_cold_prefill_worker(session, url, model, stop_event, bg_stats)) for _ in range(2)]
        await asyncio.sleep(1.5)
        t0 = time.perf_counter()
        res = await asyncio.gather(*[
            stream_chat(
                session, url, model,
                [{"role": "user", "content": f"User {i}: Write a detailed technical essay about Linux virtual memory, page tables, TLB shootdowns, and NUMA scheduling."}],
                max_tokens=300,
            )
            for i in range(8)
        ])
        wall = time.perf_counter() - t0
        stop_event.set()
        await asyncio.gather(*bg, return_exceptions=True)

    gaps = sorted([g for r in res for g in r["gaps"]])
    ttfts = sorted([r["ttft_ms"] for r in res])
    tps_list = [(r["ctok"] - 1) / r["gen_s"] for r in res if r["gen_s"] > 0]
    agg_out = sum(r["ctok"] for r in res) / wall
    print(f"  [Scenario A: Cold Storm 2x33K + Fg Decode c=8] ({label})")
    if bg_stats:
        print(f"    Bg Cold Prefill: {len(bg_stats)} reqs ({sum(x[1] for x in bg_stats)} tok), avg_lat={statistics.mean(x[0] for x in bg_stats):.2f}s")
    print(f"    Fg TTFT (ms):    P50={pct(ttfts,0.5):.0f} | P95={pct(ttfts,0.95):.0f}")
    print(f"    Fg Decode ITL:   P50={pct(gaps,0.5):.2f}ms | P95={pct(gaps,0.95):.2f}ms | P99={pct(gaps,0.99):.2f}ms | Max={max(gaps):.2f}ms")
    print(f"    Fg Throughput:   stream_med={statistics.median(tps_list):.1f} tok/s | agg_wall={agg_out:.1f} tok/s (wall={wall:.2f}s)")
    return {
        "ttft_p50": pct(ttfts, 0.5), "ttft_p95": pct(ttfts, 0.95),
        "itl_p50": pct(gaps, 0.5), "itl_p99": pct(gaps, 0.99), "itl_max": max(gaps) if gaps else 0,
        "stream_med": statistics.median(tps_list), "agg_wall": agg_out,
    }


async def scenario_b(label, url, model):
    stop_event = asyncio.Event()
    bg_stats = []
    base_doc = ("Distributed KV cache management and Ascend NPU inference optimization architecture notes. " * 1100)
    sessions_msgs = []
    for s in range(4):
        sid = uuid.uuid4().hex[:8]
        sessions_msgs.append([
            {"role": "system", "content": f"You are a concise engineering assistant for session {sid}."},
            {"role": "user", "content": f"[Session-{sid}] Context:\n{base_doc}\nTurn 1: Summarize the key theme in 80 words."},
        ])

    conn = aiohttp.TCPConnector(limit=64)
    turn1_ttfts, hot_ttfts, all_gaps, all_tps = [], [], [], []
    async with aiohttp.ClientSession(connector=conn) as session:
        bg = [asyncio.create_task(bg_cold_prefill_worker(session, url, model, stop_event, bg_stats))]
        await asyncio.sleep(1.0)
        t0 = time.perf_counter()
        for turn in range(1, 5):
            res = await asyncio.gather(*[stream_chat(session, url, model, sessions_msgs[s], max_tokens=128) for s in range(4)])
            for s, r in enumerate(res):
                if turn == 1:
                    turn1_ttfts.append(r["ttft_ms"])
                else:
                    hot_ttfts.append(r["ttft_ms"])
                all_gaps.extend(r["gaps"])
                if r["gen_s"] > 0:
                    all_tps.append((r["ctok"] - 1) / r["gen_s"])
                sessions_msgs[s].append({"role": "assistant", "content": r["text"]})
                sessions_msgs[s].append({"role": "user", "content": f"Turn {turn+1}: Add 3 bullet points based on the context."})
        wall = time.perf_counter() - t0
        stop_event.set()
        await asyncio.gather(*bg, return_exceptions=True)

    all_gaps.sort()
    hot_ttfts.sort()
    turn1_ttfts.sort()
    print(f"  [Scenario B: Multi-Turn Agent 4x4(~16K) + Bg 1x33K Cold] ({label})")
    print(f"    Turn1 Cold TTFT: P50={pct(turn1_ttfts,0.5):.0f}ms | Hot Turn2-4 TTFT: P50={pct(hot_ttfts,0.5):.0f}ms P95={pct(hot_ttfts,0.95):.0f}ms")
    print(f"    Decode ITL:      P50={pct(all_gaps,0.5):.2f}ms | P99={pct(all_gaps,0.99):.2f}ms | Max={max(all_gaps):.2f}ms")
    print(f"    Stream & Wall:   stream_med={statistics.median(all_tps):.1f} tok/s | total_wall={wall:.2f}s")
    return {
        "cold_ttft_p50": pct(turn1_ttfts, 0.5), "hot_ttft_p50": pct(hot_ttfts, 0.5),
        "itl_p50": pct(all_gaps, 0.5), "itl_p99": pct(all_gaps, 0.99),
        "stream_med": statistics.median(all_tps), "wall": wall,
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colocated-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--pd-url", default="http://127.0.0.1:8020/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    out = {}
    for label, url in [("Colocated-1card(SK=1)", args.colocated_url), ("Disagg-2P2D-Affinity(SK=0)", args.pd_url)]:
        print(f"\n================ {label} ({url}) ================")
        a = await scenario_a(label, url, args.model)
        b = await scenario_b(label, url, args.model)
        out[label] = {"scenario_a": a, "scenario_b": b}

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved JSON -> {args.json_out}")


if __name__ == "__main__":
    asyncio.run(main())
