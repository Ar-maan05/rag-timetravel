"""
rag_timetravel.api.ui_html
~~~~~~~~~~~~~~~~~~~~~~~~~~

Beautiful, single-page dashboard for browsing event traces, managing snapshots,
comparing queries, and running visual bisect debuggers.
"""

UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>rag-timetravel Dashboard</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0c10;
            --card-bg: #1f2833;
            --accent-primary: #66fcf1;
            --accent-secondary: #45f3ff;
            --text-main: #c5c6c7;
            --text-muted: #8b8c8d;
            --text-white: #ffffff;
            --border-color: #2c3540;
            --success: #2ecc71;
            --danger: #e74c3c;
            --warning: #f1c40f;
            --indigo: #6c5ce7;
            --gradient: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
            --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            line-height: 1.6;
            overflow-x: hidden;
        }

        header {
            background: rgba(31, 40, 51, 0.8);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--border-color);
            padding: 1.25rem 2rem;
            position: sticky;
            top: 0;
            z-index: 100;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .logo-container {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .logo-icon {
            width: 32px;
            height: 32px;
            border-radius: 8px;
            background: linear-gradient(135deg, var(--accent-primary), var(--indigo));
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            color: var(--bg-color);
            box-shadow: 0 0 15px rgba(102, 252, 241, 0.4);
        }

        .logo-text {
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--text-white);
            letter-spacing: -0.5px;
        }

        .logo-text span {
            color: var(--accent-primary);
        }

        nav {
            display: flex;
            gap: 0.5rem;
        }

        .nav-tab {
            background: transparent;
            border: none;
            color: var(--text-muted);
            padding: 0.6rem 1.25rem;
            font-size: 0.95rem;
            font-weight: 500;
            cursor: pointer;
            border-radius: 6px;
            transition: var(--transition);
        }

        .nav-tab:hover {
            color: var(--text-white);
            background: rgba(255, 255, 255, 0.05);
        }

        .nav-tab.active {
            color: var(--bg-color);
            background: var(--accent-primary);
            box-shadow: 0 0 15px rgba(102, 252, 241, 0.3);
            font-weight: 600;
        }

        .container {
            max-width: 1440px;
            margin: 2rem auto;
            padding: 0 2rem;
        }

        .tab-content {
            display: none;
            animation: fadeIn 0.4s ease;
        }

        .tab-content.active {
            display: block;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* Dashboard Overview Grid */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }

        .metric-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            position: relative;
            overflow: hidden;
            transition: var(--transition);
        }

        .metric-card:hover {
            transform: translateY(-3px);
            border-color: var(--accent-primary);
            box-shadow: 0 10px 20px rgba(0, 0, 0, 0.2);
        }

        .metric-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 4px;
            height: 100%;
            background: linear-gradient(to bottom, var(--accent-primary), var(--indigo));
        }

        .metric-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-muted);
            margin-bottom: 0.5rem;
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: var(--text-white);
            font-family: 'Space Mono', monospace;
        }

        .metric-sub {
            font-size: 0.8rem;
            color: var(--accent-primary);
            margin-top: 0.5rem;
        }

        /* Two-Column Layout */
        .workspace-grid {
            display: grid;
            grid-template-columns: 350px 1fr;
            gap: 2rem;
        }

        @media (max-width: 900px) {
            .workspace-grid {
                grid-template-columns: 1fr;
            }
        }

        .panel {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        .panel-header {
            padding: 1.25rem;
            border-bottom: 1px solid var(--border-color);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .panel-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: var(--text-white);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Search / List components */
        .item-list {
            overflow-y: auto;
            max-height: 600px;
        }

        .list-item {
            padding: 1rem 1.25rem;
            border-bottom: 1px solid var(--border-color);
            cursor: pointer;
            transition: var(--transition);
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .list-item:hover {
            background: rgba(255, 255, 255, 0.02);
        }

        .list-item.selected {
            background: rgba(102, 252, 241, 0.05);
            border-left: 3px solid var(--accent-primary);
        }

        .list-item-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            color: var(--text-muted);
        }

        .list-item-title {
            font-weight: 500;
            color: var(--text-white);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .badge {
            display: inline-block;
            padding: 0.2rem 0.5rem;
            font-size: 0.75rem;
            font-weight: 600;
            border-radius: 4px;
            font-family: 'Space Mono', monospace;
        }

        .badge-primary { background: rgba(102, 252, 241, 0.15); color: var(--accent-primary); }
        .badge-success { background: rgba(46, 204, 113, 0.15); color: var(--success); }
        .badge-warning { background: rgba(241, 196, 15, 0.15); color: var(--warning); }
        .badge-danger { background: rgba(231, 76, 60, 0.15); color: var(--danger); }
        .badge-indigo { background: rgba(108, 92, 231, 0.15); color: var(--indigo); }

        /* Detail Area */
        .detail-placeholder {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 4rem 2rem;
            color: var(--text-muted);
            text-align: center;
            gap: 1rem;
        }

        .detail-placeholder svg {
            width: 48px;
            height: 48px;
            stroke: var(--text-muted);
        }

        .detail-content {
            padding: 2rem;
            display: flex;
            flex-direction: column;
            gap: 2rem;
        }

        .section-header {
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--text-muted);
            margin-bottom: 0.75rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.25rem;
        }

        /* Event Timeline */
        .timeline {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            position: relative;
            padding-left: 1.5rem;
        }

        .timeline::before {
            content: '';
            position: absolute;
            left: 5px;
            top: 5px;
            width: 2px;
            height: calc(100% - 10px);
            background: var(--border-color);
        }

        .timeline-item {
            position: relative;
        }

        .timeline-dot {
            position: absolute;
            left: -20px;
            top: 5px;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background: var(--border-color);
            border: 2px solid var(--bg-color);
            transition: var(--transition);
        }

        .timeline-item.active .timeline-dot {
            background: var(--accent-primary);
            box-shadow: 0 0 10px var(--accent-primary);
        }

        .timeline-card {
            background: rgba(255, 255, 255, 0.01);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem 1.25rem;
        }

        .timeline-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
        }

        .timeline-card-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-white);
        }

        .timeline-card-time {
            font-size: 0.75rem;
            color: var(--text-muted);
            font-family: 'Space Mono', monospace;
        }

        .timeline-card-body {
            font-size: 0.9rem;
            color: var(--text-main);
            word-break: break-word;
        }

        /* Custom forms */
        .form-group {
            margin-bottom: 1.25rem;
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }

        label {
            font-size: 0.85rem;
            font-weight: 500;
            color: var(--text-white);
        }

        input[type="text"], textarea, select {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            color: var(--text-white);
            padding: 0.75rem;
            font-size: 0.9rem;
            font-family: inherit;
            outline: none;
            transition: var(--transition);
        }

        input[type="text"]:focus, textarea:focus, select:focus {
            border-color: var(--accent-primary);
            background: rgba(255, 255, 255, 0.05);
            box-shadow: 0 0 10px rgba(102, 252, 241, 0.1);
        }

        .btn {
            background: var(--accent-primary);
            color: var(--bg-color);
            border: none;
            border-radius: 6px;
            padding: 0.75rem 1.5rem;
            font-size: 0.9rem;
            font-weight: 600;
            cursor: pointer;
            transition: var(--transition);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
        }

        .btn:hover {
            opacity: 0.9;
            box-shadow: 0 0 15px rgba(102, 252, 241, 0.3);
            transform: translateY(-1px);
        }

        .btn-secondary {
            background: transparent;
            border: 1px solid var(--border-color);
            color: var(--text-white);
        }

        .btn-secondary:hover {
            background: rgba(255, 255, 255, 0.05);
            border-color: var(--text-muted);
            box-shadow: none;
        }

        /* Table */
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
        }

        th, td {
            padding: 1rem;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }

        th {
            font-weight: 600;
            color: var(--text-white);
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        td {
            font-size: 0.9rem;
        }

        tr:hover td {
            background: rgba(255, 255, 255, 0.01);
        }

        .mono {
            font-family: 'Space Mono', monospace;
        }

        /* Diff UI */
        .diff-layout {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
        }

        @media (max-width: 800px) {
            .diff-layout {
                grid-template-columns: 1fr;
            }
        }

        .diff-card {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1.25rem;
        }

        .diff-added {
            background: rgba(46, 204, 113, 0.1);
            border-left: 4px solid var(--success);
            padding: 0.75rem;
            border-radius: 4px;
            margin-bottom: 0.75rem;
        }

        .diff-removed {
            background: rgba(231, 76, 60, 0.1);
            border-left: 4px solid var(--danger);
            padding: 0.75rem;
            border-radius: 4px;
            margin-bottom: 0.75rem;
        }

        /* Bisect Visualization */
        .bisect-timeline {
            display: flex;
            flex-direction: column;
            gap: 1rem;
            margin-top: 1.5rem;
        }

        .bisect-step-card {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            transition: var(--transition);
        }

        .bisect-step-card.good {
            border-left: 4px solid var(--success);
        }

        .bisect-step-card.bad {
            border-left: 4px solid var(--danger);
        }

        /* Utility classes */
        .scrollable {
            overflow-y: auto;
            max-height: 700px;
        }

        .code-block {
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 1rem;
            font-family: 'Space Mono', monospace;
            font-size: 0.85rem;
            color: #e2e8f0;
            white-space: pre-wrap;
            overflow-x: auto;
        }

        .flex-between {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .flex-gap-1 {
            display: flex;
            gap: 1rem;
        }

        .grid-2 {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
        }

        @media (max-width: 768px) {
            .grid-2 {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <header>
        <div class="logo-container">
            <div class="logo-icon">T</div>
            <div class="logo-text">rag-<span>timetravel</span></div>
        </div>
        <nav>
            <button class="nav-tab active" onclick="switchTab('explorer')">Explorer</button>
            <button class="nav-tab" onclick="switchTab('snapshots')">Snapshots & Ingest</button>
            <button class="nav-tab" onclick="switchTab('diff')">Comparator</button>
            <button class="nav-tab" onclick="switchTab('bisect')">Bisect Debugger</button>
            <button class="nav-tab" onclick="switchTab('snapdiff')">Snapshot Diff</button>
            <button class="nav-tab" onclick="switchTab('drift')">Drift</button>
            <button class="nav-tab" onclick="switchTab('regression')">Regression</button>
        </nav>
    </header>

    <main class="container">
        <!-- Explorer Tab -->
        <div id="explorer-tab" class="tab-content active">
            <div class="metrics-grid">
                <div class="metric-card">
                    <div>
                        <div class="metric-title">Durable Event Count</div>
                        <div id="metric-events" class="metric-value">-</div>
                    </div>
                    <div class="metric-sub">total events recorded</div>
                </div>
                <div class="metric-card">
                    <div>
                        <div class="metric-title">Snapshots</div>
                        <div id="metric-snapshots" class="metric-value">-</div>
                    </div>
                    <div class="metric-sub">native index versions</div>
                </div>
                <div class="metric-card">
                    <div>
                        <div class="metric-title">LLM Generator</div>
                        <div id="metric-model" class="metric-value">-</div>
                    </div>
                    <div class="metric-sub" id="metric-model-sub">litellm model</div>
                </div>
            </div>

            <div class="workspace-grid">
                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title">Query Executions</div>
                        <button class="btn btn-secondary" style="padding: 0.4rem 0.8rem; font-size: 0.8rem;" onclick="loadQueries()">Refresh</button>
                    </div>
                    <div id="query-list" class="item-list">
                        <!-- Filled by JS -->
                    </div>
                </div>

                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title">Trace Details</div>
                    </div>
                    <div id="trace-detail" class="detail-container">
                        <div class="detail-placeholder">
                            <svg fill="none" viewBox="0 0 24 24" stroke="currentColor">
                                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                            </svg>
                            <p>Select a query execution from the list to inspect its versioned index retrieval and generation lifecycle.</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Snapshots Tab -->
        <div id="snapshots-tab" class="tab-content">
            <div class="grid-2">
                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title">Ingest Document</div>
                    </div>
                    <div class="detail-content">
                        <div class="form-group">
                            <label for="ingest-source">Source Name (e.g. file path or title)</label>
                            <input type="text" id="ingest-source" placeholder="policy_v1.txt">
                        </div>
                        <div class="form-group">
                            <label for="ingest-text">Document Content</label>
                            <textarea id="ingest-text" rows="8" placeholder="Enter full text content..."></textarea>
                        </div>
                        <button class="btn" onclick="runIngest()">Ingest & Commit</button>
                    </div>
                </div>

                <div class="panel">
                    <div class="panel-header">
                        <div class="panel-title">Execute RAG Query</div>
                    </div>
                    <div class="detail-content">
                        <div class="form-group">
                            <label for="query-text">Question</label>
                            <input type="text" id="query-text" placeholder="What is the refund policy?">
                        </div>
                        <div class="form-group">
                            <label for="query-topk">Top K Chunks</label>
                            <input type="text" id="query-topk" value="3">
                        </div>
                        <button class="btn" onclick="runQuery()">Run Query</button>
                    </div>
                </div>
            </div>

            <div class="panel" style="margin-top: 2rem;">
                <div class="panel-header">
                    <div class="panel-title">Index Snapshots</div>
                    <button class="btn" onclick="takeSnapshot()">Take Manual Snapshot</button>
                </div>
                <div class="scrollable">
                    <table>
                        <thead>
                            <tr>
                                <th>Snapshot ID</th>
                                <th>Label</th>
                                <th>LanceDB Ver</th>
                                <th>Vectors</th>
                                <th>Ingested Docs</th>
                                <th>Timestamp</th>
                            </tr>
                        </thead>
                        <tbody id="snapshots-table-body">
                            <!-- Filled by JS -->
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <!-- Comparator Tab -->
        <div id="diff-tab" class="tab-content">
            <div class="panel" style="margin-bottom: 2rem;">
                <div class="panel-header">
                    <div class="panel-title">Compare Query Executions</div>
                </div>
                <div class="detail-content">
                    <div class="grid-2">
                        <div class="form-group">
                            <label for="diff-left">Left Query (Before)</label>
                            <select id="diff-left">
                                <!-- Filled by JS -->
                            </select>
                        </div>
                        <div class="form-group">
                            <label for="diff-right">Right Query (After)</label>
                            <select id="diff-right">
                                <!-- Filled by JS -->
                            </select>
                        </div>
                    </div>
                    <button class="btn" onclick="runDiff()">Compare & Generate Report</button>
                </div>
            </div>

            <div id="diff-result-panel" class="panel" style="display: none;">
                <div class="panel-header">
                    <div class="panel-title">Diff Report</div>
                    <span id="diff-similarity-badge" class="badge"></span>
                </div>
                <div class="detail-content">
                    <div class="metrics-grid">
                        <div class="metric-card">
                            <div>
                                <div class="metric-title">Latency Delta</div>
                                <div id="diff-latency" class="metric-value">-</div>
                            </div>
                            <div class="metric-sub" id="diff-latency-sub">before vs after</div>
                        </div>
                        <div class="metric-card">
                            <div>
                                <div class="metric-title">Answer Cosine Sim</div>
                                <div id="diff-cosine" class="metric-value">-</div>
                            </div>
                            <div class="metric-sub">semantic vector alignment</div>
                        </div>
                        <div class="metric-card">
                            <div>
                                <div class="metric-title">Jaccard Index</div>
                                <div id="diff-jaccard" class="metric-value">-</div>
                            </div>
                            <div class="metric-sub">token word overlap</div>
                        </div>
                    </div>

                    <div class="grid-2">
                        <div>
                            <div class="section-header">Left Answer (Original)</div>
                            <div id="diff-left-answer" class="code-block" style="background: rgba(255, 75, 75, 0.03);"></div>
                        </div>
                        <div>
                            <div class="section-header">Right Answer (Current)</div>
                            <div id="diff-right-answer" class="code-block" style="background: rgba(75, 255, 75, 0.03);"></div>
                        </div>
                    </div>

                    <div style="margin-top: 1.5rem;">
                        <div class="section-header">Retrieval Chunks Delta</div>
                        <div id="diff-chunks">
                            <!-- Filled by JS -->
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Bisect Debugger Tab -->
        <div id="bisect-tab" class="tab-content">
            <div class="panel" style="margin-bottom: 2rem;">
                <div class="panel-header">
                    <div class="panel-title">Bisect Historical Snapshots</div>
                </div>
                <div class="detail-content">
                    <div class="form-group">
                        <label for="bisect-query">Query Text</label>
                        <input type="text" id="bisect-query" placeholder="What is the refund policy?">
                    </div>
                    <div class="grid-2">
                        <div class="form-group">
                            <label for="bisect-contains">Contains Substring (Predicate flips if present)</label>
                            <input type="text" id="bisect-contains" placeholder="e.g. 30 days">
                        </div>
                        <div class="form-group">
                            <label for="bisect-not-contains">Or Not Contains Substring</label>
                            <input type="text" id="bisect-not-contains" placeholder="e.g. no refunds">
                        </div>
                    </div>
                    <div class="form-group">
                        <label for="bisect-topk">Top K</label>
                        <input type="text" id="bisect-topk" value="3">
                    </div>
                    <button class="btn" onclick="runBisect()">Run Binary Search</button>
                </div>
            </div>

            <div id="bisect-result-panel" class="panel" style="display: none;">
                <div class="panel-header">
                    <div class="panel-title">Bisection Walkthrough</div>
                    <span id="bisect-status-badge" class="badge"></span>
                </div>
                <div class="detail-content">
                    <div id="bisect-summary-card" class="metric-card" style="margin-bottom: 1.5rem; display: none;">
                        <div>
                            <div class="metric-title">Transition Snapshot Found</div>
                            <div id="bisect-pivot-label" class="metric-value" style="font-size: 1.5rem; color: var(--success);">-</div>
                        </div>
                        <div class="metric-sub" id="bisect-pivot-sub">First snapshot where behavior changed</div>
                    </div>

                    <div class="section-header">Step-by-Step Search History (O(log N))</div>
                    <div id="bisect-steps" class="bisect-timeline">
                        <!-- Filled by JS -->
                    </div>
                </div>
            </div>
        </div>

        <!-- Snapshot Diff Tab -->
        <div id="snapdiff-tab" class="tab-content">
            <div class="panel">
                <div class="panel-header"><div class="panel-title">Visual Snapshot Diff</div></div>
                <div class="detail-content">
                    <div class="grid-2">
                        <div class="form-group">
                            <label>Snapshot A</label>
                            <select id="snapdiff-a"></select>
                        </div>
                        <div class="form-group">
                            <label>Snapshot B</label>
                            <select id="snapdiff-b"></select>
                        </div>
                    </div>
                    <button class="btn" onclick="runSnapshotDiff()">Compare Snapshots</button>
                    <div id="snapdiff-result" style="margin-top: 1rem;"></div>
                </div>
            </div>
        </div>

        <!-- Drift Tab -->
        <div id="drift-tab" class="tab-content">
            <div class="panel">
                <div class="panel-header"><div class="panel-title">Embedding Drift</div></div>
                <div class="detail-content">
                    <div class="grid-2">
                        <div class="form-group">
                            <label>From Snapshot</label>
                            <select id="drift-from"></select>
                        </div>
                        <div class="form-group">
                            <label>To Snapshot</label>
                            <select id="drift-to"></select>
                        </div>
                    </div>
                    <div class="form-group">
                        <label>Threshold</label>
                        <input type="number" id="drift-threshold" value="0.9" step="0.05" min="0" max="1">
                    </div>
                    <button class="btn" onclick="runDriftScan()">Scan Drift</button>
                    <div id="drift-result" style="margin-top: 1rem;"></div>
                </div>
            </div>
        </div>

        <!-- Regression Tab -->
        <div id="regression-tab" class="tab-content">
            <div class="panel">
                <div class="panel-header"><div class="panel-title">Golden Query Regression</div></div>
                <div class="detail-content">
                    <div class="form-group">
                        <label>Threshold</label>
                        <input type="number" id="regression-threshold" value="0.8" step="0.05" min="0" max="1">
                    </div>
                    <button class="btn" onclick="runRegression()">Run Regression Suite</button>
                    <div id="regression-result" style="margin-top: 1rem;"></div>
                </div>
            </div>
        </div>
    </main>

    <script>
        // Tab switching logic
        function switchTab(tabId) {
            document.querySelectorAll('.nav-tab').forEach(tab => tab.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));

            const activeTabButton = Array.from(document.querySelectorAll('.nav-tab')).find(tab => tab.innerText.toLowerCase().includes(tabId));
            if (activeTabButton) activeTabButton.classList.add('active');

            const contentElement = document.getElementById(`${tabId}-tab`);
            if (contentElement) contentElement.classList.add('active');

            if (tabId === 'explorer') {
                loadStats();
                loadQueries();
            } else if (tabId === 'snapshots') {
                loadSnapshots();
            } else if (tabId === 'diff') {
                populateDiffDropdowns();
            } else if (tabId === 'snapdiff' || tabId === 'drift') {
                populateSnapshotSelects();
            }
        }

        async function populateSnapshotSelects() {
            const res = await fetch('/snapshots');
            const data = await res.json();
            const ids = ['snapdiff-a', 'snapdiff-b', 'drift-from', 'drift-to'];
            ids.forEach(id => {
                const sel = document.getElementById(id);
                if (!sel) return;
                sel.innerHTML = '';
                data.snapshots.forEach(s => {
                    const opt = document.createElement('option');
                    opt.value = s.snapshot_id;
                    opt.textContent = `${s.label || s.snapshot_id.substring(0, 8)} (v${s.lancedb_version})`;
                    sel.appendChild(opt);
                });
            });
        }

        async function runSnapshotDiff() {
            const a = document.getElementById('snapdiff-a').value;
            const b = document.getElementById('snapdiff-b').value;
            const out = document.getElementById('snapdiff-result');
            out.innerHTML = 'Loading...';
            const res = await fetch(`/snapshots/${a}/${b}/diff`);
            const data = await res.json();
            out.innerHTML = `
                <div>Added: ${data.chunks_added.length} | Removed: ${data.chunks_removed.length} |
                Re-chunked docs: ${data.docs_rechunked.length} | Modified: ${data.chunks_modified.length}</div>
            `;
        }

        async function runDriftScan() {
            const from = document.getElementById('drift-from').value;
            const to = document.getElementById('drift-to').value;
            const threshold = document.getElementById('drift-threshold').value;
            const out = document.getElementById('drift-result');
            out.innerHTML = 'Scanning...';
            const res = await fetch(`/drift/${from}/${to}?threshold=${threshold}`);
            const data = await res.json();
            if (data.embedder_note) {
                out.innerHTML = `<div style="color: var(--warning)">${data.embedder_note}</div>`;
            } else {
                out.innerHTML = '';
            }
            data.sources.forEach(s => {
                const cos = s.centroid_cosine != null ? s.centroid_cosine.toFixed(3) : 'n/a';
                const color = s.incomparable ? 'var(--warning)' : (s.centroid_cosine < threshold ? 'var(--danger)' : 'var(--success)');
                out.innerHTML += `<div style="color:${color}">${s.source}: cosine=${cos} ${s.incomparable_reason || ''}</div>`;
            });
            if (!data.sources.length) out.innerHTML += '<div>No drift below threshold.</div>';
        }

        async function runRegression() {
            const threshold = document.getElementById('regression-threshold').value;
            const out = document.getElementById('regression-result');
            out.innerHTML = 'Running...';
            const res = await fetch('/regression/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ threshold: parseFloat(threshold) })
            });
            const data = await res.json();
            out.innerHTML = `<div>Exit code: ${data.exit_code} | Passed: ${data.passed}/${data.passed + data.failed}</div>`;
            data.rows.forEach(r => {
                const color = r.passed ? 'var(--success)' : 'var(--danger)';
                out.innerHTML += `<div style="color:${color}">${r.text}: recall=${r.source_recall.toFixed(2)} drift=${r.drift.toFixed(2)}</div>`;
            });
        }

        // Fetch Stats
        async function loadStats() {
            try {
                const res = await fetch('/health');
                const data = await res.json();
                document.getElementById('metric-events').innerText = data.event_count;
                document.getElementById('metric-model').innerText = data.model.split('/').pop();
                document.getElementById('metric-model-sub').innerText = data.model;

                const snapRes = await fetch('/snapshots');
                const snapData = await snapRes.json();
                document.getElementById('metric-snapshots').innerText = snapData.snapshots.length;
            } catch (err) {
                console.error("Failed to load stats:", err);
            }
        }

        // Fetch past queries
        let allQueriesList = [];
        async function loadQueries() {
            try {
                const res = await fetch('/events?event_type=query.received&limit=100');
                const data = await res.json();
                
                const list = document.getElementById('query-list');
                list.innerHTML = '';

                if (data.events.length === 0) {
                    list.innerHTML = '<div style="padding: 2rem; text-align: center; color: var(--text-muted);">No queries recorded yet.</div>';
                    return;
                }

                allQueriesList = data.events;

                data.events.forEach(event => {
                    const timeStr = new Date(event.timestamp * 1000).toLocaleTimeString();
                    const qText = event.payload.text;
                    const item = document.createElement('div');
                    item.className = 'list-item';
                    item.onclick = () => selectQuery(event.query_id, item);
                    item.innerHTML = `
                        <div class="list-item-title">${qText}</div>
                        <div class="list-item-meta">
                            <span class="mono">${event.query_id.substring(0, 8)}...</span>
                            <span>${timeStr}</span>
                        </div>
                    `;
                    list.appendChild(item);
                });
            } catch (err) {
                console.error("Failed to load queries:", err);
            }
        }

        // Select a query to view its trace
        async function selectQuery(queryId, element) {
            document.querySelectorAll('.list-item').forEach(item => item.classList.remove('selected'));
            if (element) element.classList.add('selected');

            try {
                const res = await fetch(`/query/${queryId}`);
                if (!res.ok) throw new Error("Trace not found");
                const data = await res.json();
                renderTrace(data.events);
            } catch (err) {
                document.getElementById('trace-detail').innerHTML = `
                    <div style="padding: 2rem; color: var(--danger);">Failed to load event trace: ${err.message}</div>
                `;
            }
        }

        // Render Trace Timeline
        function renderTrace(events) {
            const container = document.getElementById('trace-detail');
            container.innerHTML = '';

            const detailContent = document.createElement('div');
            detailContent.className = 'detail-content';

            const steps = [
                { type: 'query.received', label: 'Received' },
                { type: 'retrieval.executed', label: 'Retrieval' },
                { type: 'context.assembled', label: 'Context' },
                { type: 'generation.executed', label: 'Generation' },
                { type: 'query.completed', label: 'Done' },
            ];
            const byType = {};
            events.forEach(e => { byType[e.event_type] = e; });

            const pipelineBar = document.createElement('div');
            pipelineBar.style.cssText = 'display:flex;gap:0.5rem;margin-bottom:1.5rem;flex-wrap:wrap;';
            steps.forEach((step, i) => {
                const ev = byType[step.type];
                const chip = document.createElement('div');
                chip.style.cssText = 'flex:1;min-width:100px;padding:0.5rem;border-radius:6px;background:var(--bg-secondary);border:1px solid var(--border);text-align:center;font-size:0.75rem;';
                let latency = '';
                if (ev && ev.payload) {
                    if (ev.payload.latency_ms != null) latency = `${ev.payload.latency_ms.toFixed(0)}ms`;
                    if (ev.payload.total_latency_ms != null) latency = `${ev.payload.total_latency_ms.toFixed(0)}ms`;
                }
                chip.innerHTML = `<strong>${step.label}</strong><br><span style="color:var(--text-muted)">${latency || (ev ? 'ok' : '-')}</span>`;
                pipelineBar.appendChild(chip);
                if (i < steps.length - 1) {
                    const arrow = document.createElement('span');
                    arrow.textContent = '->';
                    arrow.style.color = 'var(--text-muted)';
                    arrow.style.alignSelf = 'center';
                    pipelineBar.appendChild(arrow);
                }
            });
            detailContent.appendChild(pipelineBar);

            const timeline = document.createElement('div');
            timeline.className = 'timeline';

            events.forEach(event => {
                const timeStr = new Date(event.timestamp * 1000).toLocaleTimeString() + '.' + String(Math.floor((event.timestamp % 1) * 1000)).padStart(3, '0');
                const item = document.createElement('div');
                item.className = 'timeline-item active';

                let bodyHtml = '';
                if (event.event_type === 'query.received') {
                    bodyHtml = `<strong>Query:</strong> <span style="color: var(--accent-primary)">${event.payload.text}</span>`;
                } else if (event.event_type === 'retrieval.executed') {
                    const chunkCount = event.payload.chunk_ids ? event.payload.chunk_ids.length : 0;
                    bodyHtml = `
                        <div>Retrieved <strong>${chunkCount}</strong> vectors in <strong>${event.payload.latency_ms.toFixed(1)}ms</strong></div>
                        <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 0.25rem;">Snapshot ID: ${event.payload.snapshot_id}</div>
                    `;
                } else if (event.event_type === 'context.assembled') {
                    bodyHtml = `Assembled retrieval prompt. Context length: <strong>${event.payload.token_count} words</strong>.`;
                } else if (event.event_type === 'generation.executed') {
                    bodyHtml = `
                        <div>Generated response in <strong>${event.payload.latency_ms.toFixed(1)}ms</strong> using <strong>${event.payload.model}</strong></div>
                        <div class="code-block" style="margin-top: 0.5rem; white-space: pre-wrap;">${event.payload.answer}</div>
                    `;
                } else if (event.event_type === 'query.completed') {
                    bodyHtml = `Query transaction finalized. Total round-trip latency: <strong>${event.payload.total_latency_ms.toFixed(1)}ms</strong>`;
                } else {
                    bodyHtml = `<pre class="mono" style="font-size:0.75rem">${JSON.stringify(event.payload, null, 2)}</pre>`;
                }

                item.innerHTML = `
                    <div class="timeline-dot"></div>
                    <div class="timeline-card">
                        <div class="timeline-card-header">
                            <span class="timeline-card-title">${event.event_type}</span>
                            <span class="timeline-card-time">${timeStr}</span>
                        </div>
                        <div class="timeline-card-body">${bodyHtml}</div>
                    </div>
                `;
                timeline.appendChild(item);
            });

            detailContent.appendChild(timeline);
            container.appendChild(detailContent);
        }

        // Fetch snapshots
        async function loadSnapshots() {
            try {
                const res = await fetch('/snapshots');
                const data = await res.json();
                const tbody = document.getElementById('snapshots-table-body');
                tbody.innerHTML = '';

                if (data.snapshots.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--text-muted);">No snapshots taken yet.</td></tr>';
                    return;
                }

                data.snapshots.forEach(s => {
                    const dateStr = new Date(s.timestamp * 1000).toLocaleString();
                    const tr = document.createElement('tr');
                    tr.innerHTML = `
                        <td class="mono">${s.snapshot_id.substring(0, 8)}...</td>
                        <td><span style="color: var(--accent-primary)">${s.label || 'none'}</span></td>
                        <td class="mono" style="text-align:right">${s.lancedb_version}</td>
                        <td class="mono" style="text-align:right">${s.vector_count}</td>
                        <td class="mono" style="text-align:right">${s.doc_count}</td>
                        <td style="color: var(--text-muted)">${dateStr}</td>
                    `;
                    tbody.appendChild(tr);
                });
            } catch (err) {
                console.error("Failed to load snapshots:", err);
            }
        }

        // Ingest a document
        async function runIngest() {
            const source = document.getElementById('ingest-source').value;
            const text = document.getElementById('ingest-text').value;

            if (!source || !text) {
                alert("Please provide both a source title and document text.");
                return;
            }

            try {
                const res = await fetch('/ingest', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ source, text })
                });
                const data = await res.json();
                alert(`Ingestion complete! Document ID: ${data.doc_id}`);
                document.getElementById('ingest-source').value = '';
                document.getElementById('ingest-text').value = '';
                loadSnapshots();
            } catch (err) {
                alert(`Failed to ingest document: ${err.message}`);
            }
        }

        // Run RAG Query
        async function runQuery() {
            const text = document.getElementById('query-text').value;
            const top_k = parseInt(document.getElementById('query-topk').value) || 3;

            if (!text) {
                alert("Please write a question first.");
                return;
            }

            try {
                const res = await fetch('/query', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text, top_k })
                });
                const data = await res.json();
                alert(`Query successful!\nAnswer: ${data.answer}`);
                document.getElementById('query-text').value = '';
                switchTab('explorer');
            } catch (err) {
                alert(`Query failed: ${err.message}`);
            }
        }

        // Take manual snapshot
        async function takeSnapshot() {
            const label = prompt("Enter a label for this snapshot (optional):");
            try {
                const res = await fetch('/snapshot', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ label: label || null })
                });
                await res.json();
                loadSnapshots();
            } catch (err) {
                alert(`Failed to take snapshot: ${err.message}`);
            }
        }

        // Populate Comparator dropdowns
        async function populateDiffDropdowns() {
            try {
                const res = await fetch('/events?event_type=query.received&limit=100');
                const data = await res.json();
                const leftSelect = document.getElementById('diff-left');
                const rightSelect = document.getElementById('diff-right');

                leftSelect.innerHTML = '';
                rightSelect.innerHTML = '';

                if (data.events.length === 0) {
                    leftSelect.innerHTML = '<option value="">No queries available</option>';
                    rightSelect.innerHTML = '<option value="">No queries available</option>';
                    return;
                }

                data.events.forEach(event => {
                    const textPreview = event.payload.text.length > 50 ? event.payload.text.substring(0, 50) + '...' : event.payload.text;
                    const optionText = `[${event.query_id.substring(0, 8)}] ${textPreview}`;
                    
                    const opt1 = document.createElement('option');
                    opt1.value = event.query_id;
                    opt1.innerText = optionText;

                    const opt2 = document.createElement('option');
                    opt2.value = event.query_id;
                    opt2.innerText = optionText;

                    leftSelect.appendChild(opt1);
                    rightSelect.appendChild(opt2);
                });

                // Pick second item for right dropdown if exists
                if (data.events.length > 1) {
                    rightSelect.selectedIndex = 1;
                }
            } catch (err) {
                console.error("Failed to populate dropdowns:", err);
            }
        }

        // Run Diff Comparator
        async function runDiff() {
            const leftId = document.getElementById('diff-left').value;
            const rightId = document.getElementById('diff-right').value;

            if (!leftId || !rightId) {
                alert("Please select two queries to compare.");
                return;
            }

            try {
                const res = await fetch('/diff', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ left_query_id: leftId, right_query_id: rightId })
                });
                const data = await res.json();

                document.getElementById('diff-result-panel').style.display = 'block';

                const latDelta = data.latency_delta_ms;
                const latSign = latDelta >= 0 ? '+' : '';
                document.getElementById('diff-latency').innerText = `${latSign}${latDelta.toFixed(0)} ms`;
                
                const cosSim = data.answer_similarity.embedding_cosine;
                document.getElementById('diff-cosine').innerText = cosSim.toFixed(3);
                
                const jaccard = data.answer_similarity.token_jaccard;
                document.getElementById('diff-jaccard').innerText = jaccard.toFixed(3);

                // Set similarity rating badge
                const badge = document.getElementById('diff-similarity-badge');
                if (cosSim > 0.95) {
                    badge.innerText = "Identical Answer Semantics";
                    badge.className = "badge badge-success";
                } else if (cosSim > 0.8) {
                    badge.innerText = "Similar Answer Semantics";
                    badge.className = "badge badge-warning";
                } else {
                    badge.innerText = "Divergent Answer Semantics";
                    badge.className = "badge badge-danger";
                }

                document.getElementById('diff-left-answer').innerText = data.left_answer || "No answer recorded.";
                document.getElementById('diff-right-answer').innerText = data.right_answer || "No answer recorded.";

                const chunksContainer = document.getElementById('diff-chunks');
                chunksContainer.innerHTML = '';

                if (data.chunks_added.length === 0 && data.chunks_removed.length === 0) {
                    chunksContainer.innerHTML = '<div style="color: var(--success)">Retrieval sets are identical. No chunks added or removed.</div>';
                } else {
                    data.chunks_removed.forEach(c => {
                        const div = document.createElement('div');
                        div.className = 'diff-removed';
                        div.innerHTML = `
                            <strong>REMOVED</strong> (source: ${c.source}) <span class="mono">score: ${c.score.toFixed(4)}</span>
                            <div style="font-size: 0.85rem; margin-top: 0.25rem;">${c.text}</div>
                        `;
                        chunksContainer.appendChild(div);
                    });

                    data.chunks_added.forEach(c => {
                        const div = document.createElement('div');
                        div.className = 'diff-added';
                        div.innerHTML = `
                            <strong>ADDED</strong> (source: ${c.source}) <span class="mono">score: ${c.score.toFixed(4)}</span>
                            <div style="font-size: 0.85rem; margin-top: 0.25rem;">${c.text}</div>
                        `;
                        chunksContainer.appendChild(div);
                    });
                }
            } catch (err) {
                alert(`Comparison failed: ${err.message}`);
            }
        }

        // Run Bisect
        async function runBisect() {
            const queryText = document.getElementById('bisect-query').value;
            const contains = document.getElementById('bisect-contains').value;
            const notContains = document.getElementById('bisect-not-contains').value;
            const top_k = parseInt(document.getElementById('bisect-topk').value) || 3;

            if (!queryText) {
                alert("Please provide the query text to run.");
                return;
            }
            if (!contains && !notContains) {
                alert("Please provide either a contains or not-contains substring predicate.");
                return;
            }
            if (contains && notContains) {
                alert("Provide only one of contains or not-contains.");
                return;
            }

            try {
                document.getElementById('bisect-result-panel').style.display = 'block';
                const stepsContainer = document.getElementById('bisect-steps');
                stepsContainer.innerHTML = '<div style="padding: 1rem; color: var(--accent-primary)">Running bisection across snapshots...</div>';

                const reqBody = { query_text: queryText, top_k };
                if (contains) reqBody.contains = contains;
                if (notContains) reqBody.not_contains = notContains;

                const res = await fetch('/bisect', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(reqBody)
                });
                
                if (!res.ok) {
                    const errData = await res.json();
                    throw new Error(errData.detail || "Request failed");
                }
                const data = await res.json();

                stepsContainer.innerHTML = '';

                const statusBadge = document.getElementById('bisect-status-badge');
                const summaryCard = document.getElementById('bisect-summary-card');

                if (data.found) {
                    statusBadge.innerText = "Transition Found";
                    statusBadge.className = "badge badge-success";
                    summaryCard.style.display = 'block';
                    document.getElementById('bisect-pivot-label').innerText = `${data.pivot_snapshot_id.substring(0, 8)}...`;
                    document.getElementById('bisect-pivot-sub').innerHTML = `
                        First BAD snapshot where predicate failed.<br>
                        Last GOOD snapshot was: <span style="color: var(--accent-primary)">${data.good_snapshot_id.substring(0, 8)}...</span>
                    `;
                } else {
                    statusBadge.innerText = "No Transition Found";
                    statusBadge.className = "badge badge-warning";
                    summaryCard.style.display = 'none';
                }

                data.steps.forEach((step, index) => {
                    const card = document.createElement('div');
                    const isGood = step.predicate_result;
                    card.className = `bisect-step-card ${isGood ? 'good' : 'bad'}`;
                    card.innerHTML = `
                        <div>
                            <span class="badge ${isGood ? 'badge-success' : 'badge-danger'}">Step ${index + 1}: ${isGood ? 'GOOD' : 'BAD'}</span>
                            <div style="margin-top: 0.4rem;">Snapshot: <span class="mono">${step.snapshot_id.substring(0, 8)}...</span> (LanceDB v${step.lancedb_version})</div>
                            <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 0.2rem; white-space: pre-wrap;">Answer: ${step.answer}</div>
                        </div>
                    `;
                    stepsContainer.appendChild(card);
                });
            } catch (err) {
                document.getElementById('bisect-steps').innerHTML = `<div style="color: var(--danger)">Bisection failed: ${err.message}</div>`;
            }
        }

        // Initialize dashboard
        loadStats();
        loadQueries();
    </script>
</body>
</html>
"""
