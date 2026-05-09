import React, { useState, useRef, useEffect, useCallback } from 'react'
import ReactDOM from 'react-dom/client'
import './index.css'

function App() {
  // Viewer state
  const [videoSrc, setVideoSrc] = useState(null)
  const [plotSrc, setPlotSrc] = useState(null)
  const [violinPlotSrc, setViolinPlotSrc] = useState(null)
  const [plotType, setPlotType] = useState('bandogram')
  const [videoDuration, setVideoDuration] = useState(0)
  const [plotWidth, setPlotWidth] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [currentTime, setCurrentTime] = useState(0)
  const [loopStart, setLoopStart] = useState(null)
  const [loopEnd, setLoopEnd] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [isZoomed, setIsZoomed] = useState(false)
  const [playMode, setPlayMode] = useState(null) // null | 'oneshot' | 'loop'

  // Theme
  const [theme, setTheme] = useState(() => localStorage.getItem('bp-theme') ?? 'pastel')
  useEffect(() => {
    if (theme === 'pastel') document.documentElement.dataset.theme = 'pastel'
    else delete document.documentElement.dataset.theme
    localStorage.setItem('bp-theme', theme)
  }, [theme])

  // Notes state
  const [notes, setNotes] = useState([])

  // Sidebar state
  const [config, setConfig] = useState(null)
  const [videos, setVideos] = useState([])
  const [inputs, setInputs] = useState([])
  const [selected, setSelected] = useState(null)
  const [processing, setProcessing] = useState(null) // { name, log, error? } | null

  // Corpus sidebar state
  const [corpusQuery, setCorpusQuery] = useState('')
  const [corpusResults, setCorpusResults] = useState([])

  // Sidebar resize
  const [sidebarWidth, setSidebarWidth] = useState(400)
  const sidebarDragging = useRef(false)
  const sidebarDragStartX = useRef(0)
  const sidebarDragStartWidth = useRef(0)

  const videoRef = useRef(null)
  const plotRef = useRef(null)
  const loopRef = useRef({ start: null, end: null })
  const videoFpsRef = useRef(null)
  const playModeRef = useRef(null)
  const draggingMarkerRef = useRef('end')

  const snapToFrame = (time) => {
    const fps = videoFpsRef.current
    return fps ? Math.floor(time * fps) / fps : time
  }
  useEffect(() => { loopRef.current = { start: loopStart, end: loopEnd } }, [loopStart, loopEnd])
  useEffect(() => { playModeRef.current = playMode }, [playMode])

  const fetchNotes = useCallback(async (name) => {
    try {
      const res = await fetch(`api/notes/${encodeURIComponent(name)}`)
      if (res.ok) setNotes(await res.json())
      else setNotes([])
    } catch {
      setNotes([])
    }
  }, [])

  const fetchData = useCallback(async () => {
    try {
      const [vRes, iRes] = await Promise.all([
        fetch('api/videos'),
        fetch('api/inputs'),
      ])
      if (vRes.ok) setVideos(await vRes.json())
      if (iRes.ok) setInputs(await iRes.json())
    } catch {
      // server unavailable
    }
  }, [])

  useEffect(() => {
    fetch('api/config')
      .then(r => r.json())
      .then(cfg => {
        setConfig(cfg)
        if (!cfg.corpus) fetchData()
      })
      .catch(() => {
        setConfig({})
        fetchData()
      })
  }, [fetchData])

  // Corpus search — debounced, only fires when query is non-empty
  useEffect(() => {
    if (!corpusQuery) {
      setCorpusResults([])
      return
    }
    const timer = setTimeout(() => {
      fetch(`api/corpus/search?q=${encodeURIComponent(corpusQuery)}`)
        .then(r => r.json())
        .then(setCorpusResults)
        .catch(() => {})
    }, 300)
    return () => clearTimeout(timer)
  }, [corpusQuery])

  const selectVideo = useCallback((v) => {
    setSelected(v)
    setVideoSrc(v.video)
    setPlotSrc(v.plot)
    setViolinPlotSrc(v.violin_plot ?? null)
    setPlotType('bandogram')
    setVideoDuration(0)
    setPlotWidth(0)
    setIsPlaying(false)
    setCurrentTime(0)
    setLoopStart(null)
    setLoopEnd(null)
    setIsZoomed(false)
    setPlayMode(null)
    setNotes([])
    videoFpsRef.current = v.fps ?? null
    fetchNotes(v.name)
  }, [fetchNotes])

  const _process = useCallback(async (name, apiPath, onDone) => {
    setProcessing({ name, log: 'processing…' })
    try {
      const res = await fetch(apiPath, { method: 'POST' })
      if (!res.ok) {
        const detail = await res.json().then(j => j.detail).catch(() => null)
        setProcessing({ name, log: detail || `error ${res.status}`, error: true })
        setTimeout(() => setProcessing(null), 3000)
        return
      }
      await onDone()
      setProcessing(null)
    } catch {
      setProcessing({ name, log: 'server unreachable', error: true })
      setTimeout(() => setProcessing(null), 3000)
    }
  }, [])

  const handleProcess = (name) => {
    _process(name, `api/process/${encodeURIComponent(name)}`, async () => {
      const vids = await fetch('api/videos').then(r => r.json())
      setVideos(vids)
      setInputs(await fetch('api/inputs').then(r => r.json()))
      const newVid = vids.find(v => v.name === name)
      if (newVid) selectVideo(newVid)
    })
  }

  const handleCorpusProcess = (sign, query) => {
    _process(sign.id, `api/corpus/process/${encodeURIComponent(sign.id)}`, async () => {
      const results = await fetch(`api/corpus/search?q=${encodeURIComponent(query)}`).then(r => r.json())
      setCorpusResults(results)
      const updated = results.find(s => s.id === sign.id)
      if (updated?.video) selectVideo({ name: updated.id, video: updated.video, plot: updated.plot, violin_plot: updated.violin_plot })
    })
  }

  // ── Note operations ──

  const saveNote = async () => {
    if (loopStart === null || loopEnd === null || !selected) return
    const start = Math.min(loopStart, loopEnd)
    const end = Math.max(loopStart, loopEnd)
    try {
      const res = await fetch(`api/notes/${encodeURIComponent(selected.name)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ start, end }),
      })
      if (res.ok) setNotes(await res.json())
    } catch { /* ignore */ }
  }

  const deleteNote = async (index) => {
    if (!selected) return
    try {
      const res = await fetch(`api/notes/${encodeURIComponent(selected.name)}/${index}`, {
        method: 'DELETE',
      })
      if (res.ok) setNotes(await res.json())
    } catch { /* ignore */ }
  }

  // ── Playback handlers ──

  const handleVideoLoad = () => {
    if (videoRef.current) {
      setVideoDuration(videoRef.current.duration)
      videoRef.current.play()
      setIsPlaying(true)
    }
  }

  // rVFC loop: fires on every displayed frame during playback
  const startRVFC = useCallback(() => {
    if (!videoRef.current) return
    const tick = (_now, metadata) => {
      setCurrentTime(metadata.mediaTime)
      const { start, end } = loopRef.current
      if (start !== null && end !== null && metadata.mediaTime >= end && videoRef.current) {
        if (playModeRef.current === 'oneshot') {
          videoRef.current.pause()
          setIsPlaying(false)
          setPlayMode(null)
          return
        } else {
          videoRef.current.currentTime = start
        }
      }
      if (videoRef.current && !videoRef.current.paused) {
        videoRef.current.requestVideoFrameCallback(tick)
      }
    }
    videoRef.current.requestVideoFrameCallback(tick)
  }, [])

  // Update time display when seeking while paused
  const handleSeeked = () => {
    if (videoRef.current) setCurrentTime(videoRef.current.currentTime)
  }

  const handleVideoEnded = () => { setIsPlaying(false); setPlayMode(null) }

  const handlePlotLoad = () => {
    if (plotRef.current) setPlotWidth(plotRef.current.offsetWidth)
  }

  const handleVideoClick = () => {
    if (!videoRef.current) return
    if (isPlaying) {
      videoRef.current.pause()
      setIsPlaying(false)
    } else {
      videoRef.current.play()
      setIsPlaying(true)
    }
  }

  const handlePlayModeButton = (e) => {
    if (!videoRef.current) return
    if (playMode === 'loop') {
      videoRef.current.pause()
      setIsPlaying(false)
      setPlayMode(null)
    } else {
      const mode = e.shiftKey ? 'loop' : 'oneshot'
      setPlayMode(mode)
      videoRef.current.currentTime = loopStart ?? 0
      videoRef.current.play()
      setIsPlaying(true)
    }
  }

  // ── Loop marker drag on plot ──

  const handlePlotMouseDown = (e) => {
    if (!videoRef.current || videoDuration === 0) return
    const rect = e.currentTarget.getBoundingClientRect()
    const clickedTime = snapToFrame(((e.clientX - rect.left) / rect.width) * videoDuration)
    videoRef.current.pause()
    setIsPlaying(false)
    setIsDragging(true)
    videoRef.current.currentTime = clickedTime
    if (e.shiftKey) {
      const distToStart = loopStart !== null ? Math.abs(clickedTime - loopStart) : Infinity
      const distToEnd = loopEnd !== null ? Math.abs(clickedTime - loopEnd) : Infinity
      if (distToEnd < distToStart) {
        setLoopEnd(clickedTime)
        draggingMarkerRef.current = 'end'
      } else {
        setLoopStart(clickedTime)
        draggingMarkerRef.current = 'start'
      }
    } else {
      setLoopStart(clickedTime)
      setLoopEnd(null)
      draggingMarkerRef.current = 'end'
    }
  }

  const handlePlotMouseMove = (e) => {
    if (!isDragging || !videoRef.current || videoDuration === 0) return
    const rect = e.currentTarget.getBoundingClientRect()
    const time = snapToFrame(((e.clientX - rect.left) / rect.width) * videoDuration)
    if (draggingMarkerRef.current === 'start') setLoopStart(time)
    else setLoopEnd(time)
  }

  useEffect(() => {
    const handleGlobalMouseMove = (e) => {
      if (!isDragging || !videoRef.current || videoDuration === 0 || !plotRef.current) return
      const rect = plotRef.current.getBoundingClientRect()
      const time = snapToFrame(((e.clientX - rect.left) / rect.width) * videoDuration)
      if (draggingMarkerRef.current === 'start') setLoopStart(time)
      else setLoopEnd(time)
    }

    const handleMouseUp = () => {
      if (isDragging && loopEnd !== null && videoRef.current) {
        let start = snapToFrame(Math.max(0, Math.min(videoDuration, loopStart)))
        let end = snapToFrame(Math.max(0, Math.min(videoDuration, loopEnd)))
        if (end < start) [start, end] = [end, start]
        setLoopStart(start)
        setLoopEnd(end)
        videoRef.current.play()
        setIsPlaying(true)
      }
      setIsDragging(false)
    }

    document.addEventListener('mousemove', handleGlobalMouseMove)
    document.addEventListener('mouseup', handleMouseUp)
    return () => {
      document.removeEventListener('mousemove', handleGlobalMouseMove)
      document.removeEventListener('mouseup', handleMouseUp)
    }
  }, [isDragging, loopEnd, loopStart, videoDuration])

  useEffect(() => {
    const updateWidth = () => {
      if (plotRef.current) setPlotWidth(plotRef.current.offsetWidth)
    }
    window.addEventListener('resize', updateWidth)
    return () => window.removeEventListener('resize', updateWidth)
  }, [])

  useEffect(() => {
    const handleMouseMove = (e) => {
      if (!sidebarDragging.current) return
      const newWidth = Math.max(120, Math.min(480, sidebarDragStartWidth.current + e.clientX - sidebarDragStartX.current))
      setSidebarWidth(newWidth)
    }
    const handleMouseUp = () => { sidebarDragging.current = false }
    document.addEventListener('mousemove', handleMouseMove)
    document.addEventListener('mouseup', handleMouseUp)
    return () => {
      document.removeEventListener('mousemove', handleMouseMove)
      document.removeEventListener('mouseup', handleMouseUp)
    }
  }, [])

  // ── Derived sidebar data ──

  const processedNames = new Set(videos.map(v => v.name))
  const unprocessed = inputs.filter(i => !processedNames.has(i.name))

  // ── Active plot source ──
  const activePlotSrc = plotType === 'violin' ? violinPlotSrc : plotSrc

  // ── Render ──

  return (
    <div className="h-screen flex flex-row bg-gray-900 overflow-hidden">

      {/* ── Sidebar ── */}
      <aside style={{ width: sidebarWidth }} className="bg-gray-800 flex flex-col overflow-y-auto shrink-0">
        <div className="px-3 py-2.5 border-b border-gray-700 flex items-center gap-2">
          <span className="w-1.5 h-1.5 rounded-full bg-teal-500 shrink-0" />
          <span className="text-gray-200 text-xs font-mono tracking-widest">bandogram</span>
        </div>

        {/* ── Corpus sidebar ── */}
        {config?.corpus && (
          <>
            <div className="px-3 py-2 border-b border-gray-700">
              <input
                type="text"
                value={corpusQuery}
                onChange={e => setCorpusQuery(e.target.value)}
                placeholder="search notation…"
                className="w-full bg-gray-900 text-xs text-gray-300 font-mono px-2 py-1 rounded border border-gray-700 focus:outline-none focus:border-teal-600 placeholder-gray-600"
              />
            </div>
            <div className="flex-1 overflow-y-auto">
              {corpusQuery === '' ? (
                <div className="p-3 text-xs text-gray-600 italic">Type to search</div>
              ) : corpusResults.length === 0 ? (
                <div className="p-3 text-xs text-gray-600 italic">No results</div>
              ) : (
                corpusResults.map(sign => {
                  const tracked = !!(sign.video && sign.plot)
                  const isProcessing = processing?.name === sign.id
                  return (
                    <div
                      key={sign.id}
                      onClick={() => {
                        if (isProcessing) return
                        if (tracked) selectVideo({ name: sign.id, video: sign.video, plot: sign.plot, violin_plot: sign.violin_plot })
                        else selectVideo({ name: sign.id, video: sign.corpus_video, plot: null })
                      }}
                      className={`px-3 py-1.5 border-l-2 cursor-pointer ${
                        tracked
                          ? selected?.name === sign.id
                            ? 'border-teal-500 bg-gray-700/70'
                            : 'border-teal-500/40 hover:bg-gray-700/50'
                          : selected?.name === sign.id
                            ? 'border-gray-500 bg-gray-700/50'
                            : 'border-transparent hover:bg-gray-700/30'
                      }`}
                    >
                      <div className="flex items-center gap-1.5">
                        <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${tracked ? 'bg-teal-500' : 'bg-gray-600'}`} />
                        <span className="text-xs font-mono text-gray-300 truncate flex-1">{sign.notation}</span>
                        {isProcessing ? (
                          <span
                            title={processing.log}
                            className={`text-xs shrink-0 font-mono ${processing.error ? 'text-red-400' : 'text-amber-400 animate-pulse'}`}
                          >
                            {processing.error ? '✗' : '…'}
                          </span>
                        ) : !tracked && (
                          <button
                            onClick={e => { e.stopPropagation(); handleCorpusProcess(sign, corpusQuery) }}
                            disabled={!!processing}
                            className="text-xs px-2 py-0.5 bg-blue-900/60 hover:bg-blue-800/80 border border-blue-700/40 disabled:opacity-40 disabled:cursor-not-allowed text-blue-300 rounded shrink-0 transition-colors"
                          >
                            track
                          </button>
                        )}
                      </div>
                      <div className="text-xs text-gray-500 pl-3 truncate">{sign.gloss}</div>
                    </div>
                  )
                })
              )}
            </div>
          </>
        )}

        {/* ── Data mode sidebar ── */}
        {config !== null && !config.corpus && (
          <>
            {videos.length > 0 && (
              <div>
                <div className="px-3 pt-3 pb-1 text-xs text-gray-500 uppercase tracking-widest">Processed</div>
                {videos.map(v => (
                  <button
                    key={v.name}
                    onClick={() => selectVideo(v)}
                    className={`w-full text-left px-3 py-1.5 text-xs font-mono truncate transition-colors border-l-2 ${
                      selected?.name === v.name
                        ? 'border-teal-500 bg-gray-700/70 text-gray-200'
                        : 'border-transparent text-gray-400 hover:bg-gray-700/50 hover:text-gray-200'
                    }`}
                  >
                    {v.name}
                  </button>
                ))}
              </div>
            )}

            {unprocessed.length > 0 && (
              <div>
                <div className="px-3 pt-3 pb-1 text-xs text-gray-500 uppercase tracking-widest">Untracked</div>
                {unprocessed.map(i => (
                  <div key={i.name} className="px-3 py-1.5 flex items-center gap-2">
                    <span className="text-xs font-mono text-gray-400 truncate flex-1 min-w-0">{i.name}</span>
                    {processing?.name === i.name ? (
                      <span
                        title={processing.log}
                        className={`text-xs shrink-0 font-mono ${processing.error ? 'text-red-400' : 'text-amber-400 animate-pulse'}`}
                      >
                        {processing.error ? '✗' : '…'}
                      </span>
                    ) : (
                      <button
                        onClick={() => handleProcess(i.name)}
                        disabled={!!processing}
                        className="text-xs px-2 py-0.5 bg-blue-900/60 hover:bg-blue-800/80 border border-blue-700/40 disabled:opacity-40 disabled:cursor-not-allowed text-blue-300 rounded shrink-0 transition-colors"
                      >
                        track
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}

            {videos.length === 0 && inputs.length === 0 && (
              <div className="p-3 text-xs text-gray-600 italic">
                Add .mp4 files to data/input/
              </div>
            )}
          </>
        )}

        <div className="mt-auto px-3 py-2 border-t border-gray-700 flex items-center gap-3">
          <button
            onClick={config?.corpus
              ? () => {
                  if (corpusQuery) {
                    fetch(`api/corpus/search?q=${encodeURIComponent(corpusQuery)}`)
                      .then(r => r.json())
                      .then(setCorpusResults)
                      .catch(() => {})
                  }
                }
              : fetchData
            }
            className="text-xs text-gray-500 hover:text-gray-300 transition-colors"
          >
            ↺ refresh
          </button>
          <button
            onClick={() => setTheme(t => t === 'pastel' ? 'dark' : 'pastel')}
            className="ml-auto text-xs text-gray-500 hover:text-gray-300 transition-colors"
            title="Toggle theme"
          >
            {theme === 'pastel' ? '◑ dark' : '◐ pastel'}
          </button>
        </div>
      </aside>

      {/* ── Sidebar drag handle ── */}
      <div
        className="w-1 bg-gray-700 hover:bg-teal-600/60 active:bg-teal-500 cursor-col-resize shrink-0 transition-colors"
        onMouseDown={e => {
          sidebarDragging.current = true
          sidebarDragStartX.current = e.clientX
          sidebarDragStartWidth.current = sidebarWidth
          e.preventDefault()
        }}
      />

      {/* ── Main content ── */}
      <div className="flex-1 flex flex-col overflow-hidden">

        {/* Video */}
        <div className="flex-1 bg-black flex items-center justify-center overflow-hidden relative">
          {videoSrc ? (
            <>
              <video
                ref={videoRef}
                src={videoSrc}
                className="cursor-pointer"
                style={{
                  width: isZoomed && plotWidth > 0 ? `${plotWidth}px` : 'auto',
                  height: isZoomed ? 'auto' : '100%',
                  maxWidth: isZoomed ? 'none' : '100%',
                  maxHeight: isZoomed ? 'none' : '100%',
                }}
                onLoadedMetadata={handleVideoLoad}
                onPlay={startRVFC}
                onSeeked={handleSeeked}
                onEnded={handleVideoEnded}
                onClick={handleVideoClick}
              />
              <div className="absolute bottom-4 right-4 flex flex-col gap-1.5 z-10">
                <button
                  onClick={handlePlayModeButton}
                  className={`bg-gray-800/80 hover:bg-gray-700 rounded p-1.5 transition-colors ${playMode === 'loop' ? 'text-teal-400' : 'text-gray-300'}`}
                  title={playMode === 'loop' ? 'Stop loop' : 'Play once · shift: loop'}
                >
                  {playMode === 'loop'
                    ? <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor"><path d="M2 4h10V3l3 2-3 2V6H2zm12 8H4v1l-3-2 3-2v1h10z"/></svg>
                    : <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor"><path d="M4 2l9 6-9 6z"/></svg>
                  }
                </button>
                {plotWidth > 0 && (
                  <button
                    onClick={() => setIsZoomed(!isZoomed)}
                    className="bg-gray-800/80 hover:bg-gray-700 text-gray-300 rounded p-1.5 transition-colors"
                    title={isZoomed ? 'Fit to screen' : 'Zoom to plot width'}
                  >
                    {isZoomed
                      ? <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor"><path d="M5.5 0v5.5H0v1h6.5V0zm5 0v6.5H17v-1h-5.5V0zM0 10.5v1h5.5V17h1v-6.5zm10.5 6.5h1v-5.5H17v-1h-6.5z"/></svg>
                      : <svg viewBox="0 0 16 16" width="14" height="14" fill="currentColor"><path d="M0 0v6.5h1V1h5.5V0zm9.5 0v1H15v5.5h1V0zM0 9.5V16h6.5v-1H1V9.5zm15 0V15H9.5v1H16V9.5z"/></svg>
                    }
                  </button>
                )}
                {violinPlotSrc && (
                  <button
                    onClick={() => { setPlotType(t => t === 'bandogram' ? 'violin' : 'bandogram'); setPlotWidth(0) }}
                    className="bg-gray-800/80 hover:bg-gray-700 text-gray-300 rounded p-1.5 transition-colors"
                    title={plotType === 'bandogram' ? 'Show violin plot' : 'Show bandogram'}
                  >
                    {plotType === 'bandogram'
                      ? <svg viewBox="0 0 14 14" width="14" height="14" fill="currentColor"><path d="M1,7 C1,4 3,2 5,3 C6,4 6.5,6 7,6 C7.5,6 8,4 9,3 C11,2 13,4 13,7 C13,10 11,12 9,11 C8,10 7.5,8 7,8 C6.5,8 6,10 5,11 C3,12 1,10 1,7 Z"/></svg>
                      : <svg viewBox="0 0 14 14" width="14" height="14" fill="currentColor"><rect x="0" y="0" width="14" height="2.5"/><rect x="0" y="3.8" width="14" height="2.5"/><rect x="0" y="7.6" width="14" height="2.5"/><rect x="0" y="11.4" width="14" height="2.5"/></svg>
                    }
                  </button>
                )}
              </div>
            </>
          ) : (
            <div className="flex flex-col items-center gap-3 text-gray-700 select-none">
              <svg viewBox="0 0 24 24" width="36" height="36" fill="currentColor">
                <path d="M8 5v14l11-7z"/>
              </svg>
              <span className="text-sm font-mono">Select a video</span>
            </div>
          )}
        </div>

        {/* Timeline */}
        <div className="bg-gray-800 border-y border-gray-700 flex items-center justify-center" style={{ height: '2em' }}>
          {videoDuration > 0 && plotWidth > 0 ? (
            <div className="relative" style={{ width: `${plotWidth}px`, height: '100%' }}>
              {loopStart !== null && loopEnd !== null && (
                <>
                  <div
                    className="absolute bottom-0 bg-purple-900/50"
                    style={{
                      left: `${(loopStart / videoDuration) * 100}%`,
                      width: `${((loopEnd - loopStart) / videoDuration) * 100}%`,
                      height: '40%',
                      zIndex: 1,
                    }}
                  />
                  <div
                    className="absolute bottom-0 flex items-center justify-center text-gray-200 text-xs font-mono pointer-events-none"
                    style={{
                      left: `${(loopStart / videoDuration) * 100}%`,
                      width: `${((loopEnd - loopStart) / videoDuration) * 100}%`,
                      height: '40%',
                      zIndex: 10,
                    }}
                  >
                    {(loopEnd - loopStart).toFixed(2)}s
                  </div>
                </>
              )}
              {Array.from({ length: Math.ceil(videoDuration) }).map((_, i) => (
                <div
                  key={i}
                  className="absolute top-0 bottom-0 w-px bg-gray-600/70"
                  style={{ left: `${(i / videoDuration) * 100}%`, zIndex: 2 }}
                >
                  <span className="absolute top-0 left-0.5 text-gray-500" style={{ fontSize: '9pt', zIndex: 3 }}>
                    {i}s
                  </span>
                </div>
              ))}
              {/* Playhead */}
              <div
                className="absolute top-0 bottom-0 w-px bg-gray-400/60 pointer-events-none"
                style={{ left: `${(currentTime / videoDuration) * 100}%`, zIndex: 3 }}
              />
              {loopStart !== null && (
                <>
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-red-500 pointer-events-none"
                    style={{ left: `${(loopStart / videoDuration) * 100}%`, zIndex: 4 }}
                  />
                  <span
                    className="absolute top-1/2 -translate-y-1/2 text-red-400 text-xs font-mono bg-gray-800 px-1"
                    style={{ left: `${(loopStart / videoDuration) * 100}%`, transform: 'translate(-100%, -50%)', zIndex: 5 }}
                  >
                    {loopStart.toFixed(2)}s
                  </span>
                </>
              )}
              {loopEnd !== null && (
                <>
                  <div
                    className="absolute w-0.5 bg-blue-500 pointer-events-none"
                    style={{ left: `${(loopEnd / videoDuration) * 100}%`, top: 0, bottom: 0, zIndex: 4 }}
                  />
                  <span
                    className="absolute top-1/2 -translate-y-1/2 text-blue-400 text-xs font-mono bg-gray-800 px-1"
                    style={{ left: `${(loopEnd / videoDuration) * 100}%`, transform: 'translate(0%, -50%)', zIndex: 5 }}
                  >
                    {loopEnd.toFixed(2)}s
                  </span>
                </>
              )}
            </div>
          ) : (
            <div className="text-gray-600 text-xs font-mono">
              {videoSrc ? 'loading…' : ''}
            </div>
          )}
        </div>

        {/* Annotation line */}
        <div className="bg-gray-800 border-b border-gray-700 flex items-center justify-center" style={{ height: '2em' }}>
          {videoDuration > 0 && plotWidth > 0 && (
            <div className="relative" style={{ width: `${plotWidth}px`, height: '100%' }}>
              {notes.map((note, i) => (
                <div
                  key={i}
                  className="absolute top-1 bottom-1 rounded-sm bg-teal-700/70 hover:bg-teal-700/90 cursor-pointer border border-teal-400/40"
                  style={{
                    left: `${(note.start / videoDuration) * 100}%`,
                    width: `${Math.max(((note.end - note.start) / videoDuration) * 100, 0.3)}%`,
                    zIndex: 2,
                  }}
                  onClick={(e) => {
                    if (e.shiftKey) {
                      deleteNote(i)
                    } else {
                      setLoopStart(note.start)
                      setLoopEnd(note.end)
                      if (videoRef.current) {
                        videoRef.current.currentTime = note.start
                        if (!isPlaying) { videoRef.current.play(); setIsPlaying(true) }
                      }
                    }
                  }}
                  title={`${note.start.toFixed(2)}s – ${note.end.toFixed(2)}s · shift+click to delete`}
                />
              ))}
              {loopStart !== null && loopEnd !== null && (
                <button
                  className="absolute top-1 bottom-1 px-1 bg-green-800/80 hover:bg-green-700 text-green-300 text-xs rounded flex items-center justify-center"
                  style={{
                    left: `${(Math.min(loopStart, loopEnd) / videoDuration) * 100}%`,
                    zIndex: 10,
                  }}
                  onClick={saveNote}
                  title="Save span as note"
                >
                  +
                </button>
              )}
            </div>
          )}
        </div>

        {/* Plot */}
        <div className="flex-1 bg-gray-900 flex items-start justify-center overflow-hidden relative">
          {activePlotSrc ? (
            <>
              <img
                ref={plotRef}
                src={activePlotSrc}
                alt="Plot"
                className="max-h-full max-w-full object-contain cursor-pointer select-none"
                onLoad={handlePlotLoad}
                onMouseDown={handlePlotMouseDown}
                onMouseMove={handlePlotMouseMove}
                draggable={false}
              />
              {videoDuration > 0 && plotWidth > 0 && loopStart !== null && (
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-red-500 pointer-events-none"
                  style={{ left: `calc(50% + ${((loopStart / videoDuration) - 0.5) * plotWidth}px)` }}
                />
              )}
              {videoDuration > 0 && plotWidth > 0 && loopEnd !== null && (
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-blue-500 pointer-events-none"
                  style={{ left: `calc(50% + ${((loopEnd / videoDuration) - 0.5) * plotWidth}px)` }}
                />
              )}
              {videoDuration > 0 && plotWidth > 0 && loopStart === null && (
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-red-500 pointer-events-none"
                  style={{ left: `calc(50% + ${((currentTime / videoDuration) - 0.5) * plotWidth}px)` }}
                />
              )}
            </>
          ) : (
            <div className="flex items-center justify-center h-full text-gray-600 text-sm">
              {videoSrc && activePlotSrc !== null ? 'Loading plot…' : ''}
            </div>
          )}
        </div>

      </div>
    </div>
  )
}

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
)
