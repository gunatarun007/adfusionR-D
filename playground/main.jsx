import React, { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Upload,
  Film,
  RotateCcw,
  ImagePlus,
  Check,
  Play,
  Pause,
  Maximize,
  Minimize,
  Volume2,
  VolumeX,
  Download,
  Activity,
  ChevronDown,
  Clock3,
  LoaderCircle,
  Monitor,
  ShieldCheck,
  TriangleAlert,
  X,
  ArrowRight,
  Layers,
  ScanLine,
} from "lucide-react";
import "@fontsource-variable/inter/index.css";
import "./style.css";

async function request(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok)
    throw Error(
      typeof body.detail === "string"
        ? body.detail
        : "Local request failed. Check the server window.",
    );
  return body;
}
const time = (s) =>
  Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
const pct = (x) => (x == null ? "—" : (x * 100).toFixed(1) + "%");
const url = (job, kind) => "/api/media/" + job.key + "/" + kind;
function Player({ job }) {
  const main = useRef(),
    other = useRef(),
    box = useRef();
  const [t, T] = useState(0),
    [playing, P] = useState(false),
    [mute, M] = useState(false),
    [full, F] = useState(false),
    [mode, Mode] = useState("result"),
    [error, E] = useState("");
  const paired = job.state === "done";
  const dur = job.meta.duration;
  function pause() {
    main.current?.pause();
    other.current?.pause();
    P(false);
  }
  function seek(value) {
    const s = Number(value);
    T(s);
    for (const v of [main.current, other.current])
      if (v?.readyState) v.currentTime = s;
  }
  async function play() {
    E("");
    try {
      if (main.current.ended) seek(0);
      if (other.current) other.current.currentTime = main.current.currentTime;
      await Promise.all([main.current.play(), other.current?.play()]);
      P(true);
    } catch {
      pause();
      E("Could not start playback. Retry once the clips load.");
    }
  }
  useEffect(() => {
    let id;
    function tick() {
      const a = main.current,
        b = other.current;
      if (a && !a.paused) {
        T(a.currentTime);
        if (b && b.readyState >= 2 && !b.seeking) {
          const diff = a.currentTime - b.currentTime;
          if (Math.abs(diff) > 0.075) b.currentTime = a.currentTime;
          b.playbackRate = Math.abs(diff) > 0.02 ? 1 + diff * 0.35 : 1;
        }
      }
      id = requestAnimationFrame(tick);
    }
    tick();
    const fs = () => F(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", fs);
    return () => {
      cancelAnimationFrame(id);
      document.removeEventListener("fullscreenchange", fs);
    };
  }, []);
  const toggle = () => (playing ? pause() : play());
  return (
    <div ref={box} className="player">
      <div className={"screen " + (paired ? "pair" : "")}>
        <div>
          <video
            ref={main}
            muted={mute}
            onEnded={() => {
              pause();
              T(dur);
            }}
            onError={() =>
              E("Playback unavailable. Use an H.264 MP4 in Chrome or Edge.")
            }
            src={url(job, "original")}
            playsInline
            onClick={toggle}
          />
          <span>Original</span>
        </div>
        {paired && (
          <div>
            <video
              ref={other}
              key={mode}
              onLoadedMetadata={(e) =>
                (e.target.currentTime = main.current.currentTime)
              }
              src={url(job, mode)}
              muted
              playsInline
              onClick={toggle}
            />
            <select
              aria-label="Processed view"
              value={mode}
              onChange={(e) => {
                pause();
                Mode(e.target.value);
              }}
            >
              <option value="result">Processed</option>
              <option value="tracking">Tracking and boundaries</option>
              <option value="mask">Segmentation</option>
            </select>
          </div>
        )}
      </div>
      {error && <div role="alert">{error}</div>}
      <div className="controls flex items-center gap-4">
        <button aria-label={playing ? "Pause" : "Play"} onClick={toggle}>
          {playing ? <Pause /> : <Play fill="currentColor" />}
        </button>
        <span>
          {time(t)} / {time(dur)}
        </span>
        <input
          aria-label="Seek"
          type="range"
          min="0"
          max={dur}
          step="0.001"
          value={t}
          onChange={(e) => seek(e.target.value)}
        />
        {job.meta.audio && (
          <button
            aria-label={mute ? "Unmute" : "Mute"}
            onClick={() => M(!mute)}
          >
            {mute ? <VolumeX /> : <Volume2 />}
          </button>
        )}
        <button
          aria-label="Fullscreen"
          onClick={() =>
            full ? document.exitFullscreen() : box.current.requestFullscreen()
          }
        >
          {full ? <Minimize /> : <Maximize />}
        </button>
      </div>
    </div>
  );
}
function Illustration() {
  return (
    <svg className="illu" viewBox="0 0 168 108" fill="none" aria-hidden="true">
      <g transform="rotate(-12 80 55)">
        <rect
          x="31"
          y="17"
          width="96"
          height="72"
          rx="9"
          fill="#e4e9e7"
          stroke="#c5d1cd"
        />
        <path d="M38 26h82v54H38z" fill="#f7f9f8" />
      </g>
      <rect
        x="37"
        y="18"
        width="101"
        height="75"
        rx="8"
        fill="#fff"
        stroke="#aec6be"
      />
      <clipPath id="land">
        <rect x="43" y="24" width="89" height="63" rx="4" />
      </clipPath>
      <g clipPath="url(#land)">
        <path fill="#d7f4ec" d="M43 24h89v63H43z" />
        <circle fill="#ffa673" cx="104" cy="43" r="10" />
        <path d="M42 76l24-30 27 28 21-19 22 17v18H42" fill="#74c4ae" />
        <path d="M42 67l25-8 26 12 19-5 24 9v16H42" fill="#238574" />
        <path d="M42 84l21-14 25 10 48-13v22H42" fill="#19584f" />
      </g>
      <g stroke="#143f38" strokeWidth="2.7" strokeLinecap="round">
        <path d="M32 30V13h18m76 0h17v17M32 81v17h18m76 0h17V81" />
      </g>
      <circle cx="86" cy="55" r="15" fill="#fff" />
      <path d="M82 48v14l11-7z" fill="#183e35" />
    </svg>
  );
}
function Geometry({job}) {
  const [view,setView] = useState("grid");
  const g=job.geometry;
  const modes={
    grid:["Perspective grid","The grid extends the poster edges over the selected wall."],
    depth:["Estimated depth","Warmer colors indicate nearer surfaces. Depth is relative."],
    planes:["Wall planes","Colors group supported wall patches. P"+g.plane+" holds the poster."],
    orientation:["Surface orientation","Arrows show the image direction of outward normals. A dot indicates a front-facing estimate."],
    quad:["Final quadrilateral","Corners 1–4 follow the artwork clockwise on the reference frame."],
    confidence:["Geometry confidence",g.method]
  };
  return <details className="card diag">
    <summary className="flex items-center gap-3"><Activity />Wall geometry<ChevronDown className="ml-auto" /></summary>
    <div className="inside">
      <div className="flex flex-wrap items-center gap-4 justify-between mb-4">
        <select aria-label="Geometry view" className="border rounded-lg px-3 py-2" value={view} onChange={e=>setView(e.target.value)}>
          {Object.entries(modes).map(([k,[name]])=><option key={k} value={k}>{name}</option>)}
        </select>
        <span className="text-sm">{g.confidence} confidence · {g.adjusted?"Perspective applied":"Original placement retained"}</span>
      </div>
      {view==="confidence" ? <dl>
        {[
          ["Orientation evidence",g.method],
          ["Camera estimate",g.intrinsics],
          ["Focal length in analysis pixels",g.focal_px.toFixed(1)],
          ["Corner change under focal variation",g.focal_sensitivity_px.toFixed(1)+" px"],
          ["Wall normal in camera coordinates",g.normal.map(n=>n.toFixed(3)).join(", ")],
          ["Depth inference",g.runtime.adapter+" · "+g.runtime.seconds.toFixed(2)+" s"],
          ["Peak depth process memory",Math.round(g.runtime.peak_ram_mb)+" MB"],
        ].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
      </dl> : <a href={url(job,view)} target="_blank" rel="noreferrer"><img className="w-full rounded-xl" src={url(job,view)} alt={modes[view][0]} /></a>}
      <p>{modes[view][1]} Confidence describes agreement between cues. Camera calibration and absolute distances are unknown.</p>
    </div>
  </details>
}
function Diagnostics({ job }) {
  let d = job || {};
  const values = [
    ["Method", d.method],
    ["Tracked interval", d.tracked ? `First ${d.tracked} of ${d.frames} frames${d.tracked < d.frames ? " · remainder unchanged" : ""}` : "—"],
    ["Processing time", d.seconds != null ? d.seconds.toFixed(2) + " s" : "—"],
    ["Processing FPS", d.fps?.toFixed(2)],
    ["Peak Python memory", d.memory && Math.round(d.memory) + " MB"],
    ["Placement confidence¹", pct(d.confidence)],
    ["Median tracking RMS", d.error != null ? d.error.toFixed(3) + " px" : "—"],
    ["Mean visibility", pct(d.visibility)],
    ["Mean occlusion", pct(d.occlusion)],
    ["Peak occlusion", pct(d.peak)],
    ["Person model calls", d.calls],
  ];
  return (
    <details className="card diag">
      <summary className="flex items-center gap-3">
        <Activity />
        Technical diagnostics
        <ChevronDown className="ml-auto" />
      </summary>
      <div className="inside">
        {d.reason && <p className="mb-4">Reason · {d.reason}</p>}
        <dl>
          {values.map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v ?? "—"}</dd>
            </div>
          ))}
        </dl>
        <p>
          ¹ Proxy based on median tracking consensus × mean visibility. This is
          not a calibrated probability. Memory excludes FFmpeg.
        </p>
        {d.state === "done" && (
          <div className="flex flex-wrap gap-4 mt-4">
            {["tracking", "mask"].map((k) => (
              <a key={k} href={url(d, k)} target="_blank" rel="noreferrer">
                {k === "tracking" ? "Tracking" : "Segmentation"} preview ↗
              </a>
            ))}
          </div>
        )}
      </div>
    </details>
  );
}
function Creative({job,files}) {
  const c=job.creative;
  return <section className="card mt-5 grid gap-5 md:grid-cols-2 items-center p-6">
    <a href={url(job,"adapted")} target="_blank" rel="noreferrer">
      <img className="max-h-64 w-full object-contain" alt="Adapted artwork" src={url(job,"adapted")} />
    </a>
    <div className="grid gap-2 text-sm min-w-0">
      <h2 className="text-lg font-semibold">Adapted artwork</h2>
      <div className="truncate">{files[c.selected-1]?.name || "ALTO"} · Format {c.selected} of {c.formats}</div>
      <div>{c.layout} · {c.canvas_px.join(" × ")} px</div>
      <div>Projected surface · {c.apparent_px.join(" × ")} px average edges</div>
      <div>Estimated ratio · {c.estimated.toFixed(3)} ∶ 1 · {pct(c.confidence)} confidence</div>
      <div className="text-slate-600">{c.method}</div>
      {c.override ? <b>Manual ratio applied · {c.ratio.toFixed(3)} ∶ 1</b> :
        c.confidence<.45 && <p className="text-amber-800">Uncertain perspective. Use a known width-to-height ratio for a closer fit.</p>}
    </div>
  </section>
}

function App() {
  const [ratio,setRatio]=useState("");
  const [variants,setVariants]=useState([]);
  const [placement, setPlacement] = useState("wall");
  const adaptive=["auto","screen","replace"].includes(placement);
  const [job, J] = useState(null),
    [name, N] = useState(""),
    [ad, A] = useState(null),
    [drag, D] = useState(false),
    [err, E] = useState(""),
    [pending, B] = useState(false),
    [src, S] = useState("/api/alto");
  const file = useRef(),
    art = useRef();
  const state = job?.state,
    done = state === "done",
    running = ["running", "queued"].includes(state),
    busy = pending || running;
  useEffect(() => {
    if (!ad) {
      S("/api/alto");
      return;
    }
    const u = URL.createObjectURL(ad);
    S(u);
    return () => URL.revokeObjectURL(u);
  }, [ad]);
  useEffect(() => {
    if (!running) return;
    let stopped = false,
      id;
    async function poll() {
      try {
        const x = await request("/api/clips/" + job.key);
        if (!stopped) {
          J(x);
          E("");
        }
      } catch (e) {
        if (!stopped) E("Connection interrupted. Retrying local engine…");
      }
      if (!stopped) id = setTimeout(poll, 400);
    }
    poll();
    return () => {
      stopped = true;
      clearTimeout(id);
    };
  }, [running, job?.key]);
  async function upload(f) {
    if (!f || busy || job) return;
    E("");
    B(true);
    const data = new FormData();
    data.append("video", f);
    try {
      J(await request("/api/clips", { method: "POST", body: data }));
      N(f.name);
    } catch (e) {
      E(e.message);
    } finally {
      B(false);
      file.current.value = "";
    }
  }
  async function generate() {
    B(true);
    E("");
    const data = new FormData();
    data.append("mode", placement);
    if (ad) data.append("art", ad);
    if(adaptive){
      if(ratio.trim()) data.append("ratio",ratio.trim());
      variants.forEach(f=>data.append("variants",f));
    }
    try {
      await request("/api/clips/" + job.key + "/generate", {
        method: "POST",
        body: data,
      });
      J({ ...job, state: "queued", stage: "Starting" });
    } catch (e) {
      E(e.message);
    } finally {
      B(false);
    }
  }
  async function reset() {
    const key = job?.key;
    J(null);
    N("");
    A(null);setVariants([]);setRatio("");
    E("");
    if (key)
      await request("/api/clips/" + key, { method: "DELETE" }).catch(() =>
        E("The previous files are still on disk."),
      );
  }
  const meta = job?.meta;
  return (
    <>
      <header>
        <div className="wrap flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="logo">
              <Layers />
            </div>
            <strong>AdFusion</strong>
            <span className="version">v0.4.3 research</span>
          </div>
          <div className="local flex items-center gap-2">
            <i /> Local engine
          </div>
        </div>
      </header>
      <main className="wrap">
        <div className="titlerow flex items-center justify-between gap-3">
          <h1>Research playground</h1>
          <button
            className="textbtn"
            disabled={busy || (!job && !ad && !err)}
            onClick={reset}
          >
            <RotateCcw />
            Reset
          </button>
        </div>
        <div className="layout">
          <section className="card media flex flex-col">
            <div className="sectiontitle flex items-center gap-2">
              <Film />
              {done ? "Compare videos" : "Source video"}
              {meta && (
                <span className="ml-auto text-xs font-normal">
                  {meta.width} × {meta.height} · {meta.fps} fps
                </span>
              )}
            </div>
            <input
              hidden
              ref={file}
              id="video"
              type="file"
              accept=".mp4,video/mp4"
              onChange={(e) => upload(e.target.files[0])}
            />
            {job ? (
              <>
                <Player key={job.key + done} job={job} />
                {meta.original_duration && (
                  <p className="mt-3 text-sm text-emerald-800 flex gap-2 items-center">
                    <Clock3 />
                    Using the first {meta.duration.toFixed(2)} s of{" "}
                    {meta.original_duration.toFixed(2)} s. Your original file is
                    unchanged.
                  </p>
                )}
                <div className="filename flex gap-2 items-center">
                  <Film />
                  <span className="truncate">{name}</span>
                  <span className="ml-auto shrink-0">
                    {meta.duration.toFixed(2)} s ·{" "}
                    {meta.audio ? "AAC" : "Silent"}
                  </span>
                </div>
              </>
            ) : (
              <div
                className={"drop " + (drag ? "drag" : "")}
                onDragOver={(e) => {
                  e.preventDefault();
                  D(true);
                }}
                onDragLeave={() => D(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  D(false);
                  upload(e.dataTransfer.files[0]);
                }}
                onClick={() => file.current.click()}
              >
                <Illustration />
                <h2>{pending ? "Preparing video…" : "Drop a video here"}</h2>
                <p>MP4 · Up to 720p · Longer videos use the first 20 seconds</p>
                <button
                  className="secondary"
                  disabled={busy}
                  onClick={(e) => {
                    e.stopPropagation();
                    file.current.click();
                  }}
                >
                  <Upload />
                  Browse files
                </button>
              </div>
            )}
          </section>
          <section className="card artwork flex flex-col">
            <div className="sectiontitle flex items-center gap-2">
              <ImagePlus />
              Advertisement
            </div>
            <label className="grid gap-2 text-sm font-medium">Placement mode
              <select className="border border-emerald-900/20 bg-white rounded-xl p-3 w-full" value={placement} disabled={busy || (!!job && state !== "ready")} onChange={e=>setPlacement(e.target.value)}>
                <option value="auto">Automatic</option>
                <option value="wall">Wall placement</option>
                <option value="replace">Billboard or poster · Print</option>
                <option value="horizontal">Horizontal surface</option>
                <option value="screen">TV or monitor · Illuminated</option>
                <option value="product">Physical product — Experimental</option>
              </select>
            </label>
            <div className="creative">
              <img src={src} alt="Advertisement preview" />
              <div className="min-w-0">
                <strong className="truncate block">
                  {ad ? ad.name : "ALTO"}
                </strong>
                <p>{ad ? "Custom artwork" : "Default artwork"}</p>
              </div>
              {ad ? (
                <button
                  disabled={busy || (!!job && state !== "ready")}
                  aria-label="Restore ALTO"
                  onClick={() => {A(null);setVariants([])}}
                >
                  <X />
                </button>
              ) : (
                <Check className="ml-auto" />
              )}
            </div>
            <input
              hidden
              id="art" multiple={adaptive}
              type="file"
              ref={art}
              accept="image/png,image/jpeg"
              onChange={(e) => {
                const files=Array.from(e.target.files);
                if(files.length>6){E("Choose up to six formats.");e.target.value="";return;}
                A(files[0] || null);
                setVariants(files.slice(1));
                E("");
                e.target.value = "";
              }}
            />
            <button
              className="secondary w-full"
              disabled={busy || (!!job && state !== "ready")}
              onClick={() => art.current.click()}
            >
              <Upload />
              {adaptive?"Upload brand formats":"Upload image"}
            </button>
            <p className="hint">{adaptive?"1–6 opaque PNG or JPG files":"Opaque PNG or JPG"}</p>
            {adaptive && <>
              {variants.length>0 && <ul className="text-xs text-slate-600">{variants.map((f,i)=><li key={i} className="truncate">{i+2}. {f.name}</li>)}</ul>}
              <label className="grid gap-2 text-sm font-medium mt-3">Surface aspect ratio
                <input className="border border-emerald-900/20 rounded-xl p-3 w-full" disabled={busy || (!!job && state!=="ready")} placeholder="Auto-detect or enter 16:9" value={ratio} onChange={e=>setRatio(e.target.value)} />
              </label>
              <p className="hint">Width to height · Applies to replacement surfaces</p>
            </>}
            <div className="mt-auto pt-5">
              {running && (
                <div role="status">
                  <div className="flex justify-between gap-1">
                    <b>{job.stage}</b>
                    <span>{(job.seconds || 0).toFixed(1)} s</span>
                  </div>
                  {job.total > 0 && (
                    <>
                      <progress max={job.total} value={job.current} />
                      <small>
                        {job.current} / {job.total} frames
                      </small>
                    </>
                  )}
                </div>
              )}
              {done ? (
                <>
                  <p className="success">
                    <Check />
                    Complete in {job.seconds.toFixed(1)} s
                  </p>
                  <a
                    className="primary"
                    href={url(job, "result") + "?download=true"}
                    download
                  >
                    <Download />
                    Download video
                  </a>
                </>
              ) : job?.reason ? (
                <button className="primary" onClick={reset}>
                  Test another video
                  <ArrowRight />
                </button>
              ) : (
                <button
                  className="primary"
                  disabled={state !== "ready" || busy}
                  onClick={generate}
                >
                  {running ? (
                    <>
                      <LoaderCircle className="animate-spin" />
                      Processing
                    </>
                  ) : (
                    <>
                      <ScanLine />
                      Generate
                    </>
                  )}
                </button>
              )}
            </div>
          </section>
        </div>
        {(err || job?.reason) && (
          <div role="alert" className="alert">
            <TriangleAlert />
            <div>
              <strong>
                {state === "rejected"
                  ? "No suitable placement"
                  : state === "failed"
                    ? "Processing failed"
                    : "Check your input"}
              </strong>
              <p>{err || job.reason}</p>
              {state === "rejected" && (
                <p>
                  Try a continuous shot with a clear surface and stable background details. No ad was
                  inserted.
                </p>
              )}
            </div>
          </div>
        )}
        {job?.surface_lock && <section className="card mt-5 p-5">
          <h2 className="font-semibold">Surface Lock · {job.surface_lock.locked ? "Stationary display" : "Following motion"}</h2>
          <p className="text-sm text-slate-600 mt-2">Median tracking confidence {pct(job.surface_lock.confidence)} · {job.surface_lock.recoveries.length} frames recovered from keyframes</p>
          <p className="text-sm mt-1">Select Tracking and boundaries to inspect the aperture against the physical bezel.</p>
        </section>}
        {job?.creative && <Creative job={job} files={[ad,...variants]} />}
        {job?.surface && (
          <details className="card diag" open={state === "rejected"}>
            <summary className="flex items-center gap-3">
              <Activity />Surface Discovery<ChevronDown className="ml-auto" />
            </summary>
            <div className="inside">
              <div className="flex flex-wrap gap-5 mb-4 text-sm">
                {[["#269440","Surface"],["#d44242","Excluded"],["#dbad00","Candidates"],["#176aff","Selected"]].map(([color,label])=>
                  <span key={label} className="flex items-center gap-2"><span style={{backgroundColor:color,width:12,height:12,borderRadius:3}}/>{label}</span>)}
              </div>
              <a href={url(job,"surface")} target="_blank" rel="noreferrer">
                <img src={url(job,"surface")} className="w-full rounded-xl" alt="Surface regions and candidate outlines on the reference frame" />
              </a>
              <p>Reference frame · {job.surface.planes} regions · {job.surface.candidates.length} sample candidates</p>
              {Object.entries(job.surface.reasons).map(([reason,count])=>
                <div key={reason} className="flex justify-between gap-3 mt-2 text-sm"><span>{reason}</span><strong>{count.toLocaleString()}</strong></div>)}
            </div>
          </details>
        )}
        {job?.geometry && <Geometry job={job} />}
        <Diagnostics job={job} />
        <footer className="flex justify-between gap-4 flex-wrap">
          <span>
            <ShieldCheck />
            Files stay on this computer
          </span>
          <span>
            <Monitor />
            H.264 MP4 · Constant frame rate · Upright pixels
          </span>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
