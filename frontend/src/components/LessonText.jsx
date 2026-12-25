import React, { useState, useMemo, useRef, useEffect } from 'react';
import './LessonText.css';

const MAX_DEPTH = 6;
const ESCAPABLE = new Set(['\\', '`', '*', '_', '|', '#', '>', '~', '[', ']']);
const FENCE_RE = /^ {0,3}(`{3,}|~{3,})([^\n]*)$/;
const HEADING_RE = /^ {0,3}(#{1,6})(?:\s+(.*))?$/;
const HR_RE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const QUOTE_RE = /^ {0,3}>\s?(.*)$/;
const LIST_RE = /^([ \t]*)([-*+]|(\d+)[.)])\s+(.*)$/;

function isEscaped(str, idx) {
  let slashes = 0;
  for (let i = idx - 1; i >= 0 && str[i] === '\\'; i--) slashes++;
  return slashes % 2 === 1;
}

function measureIndent(ws) {
  return ws.replace(/\t/g, '  ').length;
}

function splitTableRow(line) {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !isEscaped(s, s.length - 1)) s = s.slice(0, -1);

  const cells = [];
  let current = '';
  let inCode = 0;

  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '\\' && inCode === 0 && i + 1 < s.length && s[i + 1] === '|') {
      current += '|';
      i++;
      continue;
    }
    if (ch === '`') {
      let run = 1;
      while (i + run < s.length && s[i + run] === '`') run++;
      if (inCode === 0) inCode = run;
      else if (inCode === run) inCode = 0;
      current += s.slice(i, i + run);
      i += run - 1;
      continue;
    }
    if (ch === '|' && inCode === 0) {
      cells.push(current.trim());
      current = '';
      continue;
    }
    current += ch;
  }

  cells.push(current.trim());
  return cells;
}

function parseTableDelimiter(line, headerCount, isLastLine) {
  const trimmed = line.trim();
  if (!trimmed || !trimmed.includes('-') || !/^[\s|:-]+$/.test(trimmed)) {
    return null;
  }
  if ((headerCount === 1 || isLastLine) && !trimmed.includes('|')) {
    return null;
  }

  const cells = splitTableRow(trimmed);
  if (cells.length === 0) return null;

  if (isLastLine) {
    if (cells.length > headerCount) return null;
    for (let i = 0; i < cells.length; i++) {
      const cell = cells[i];
      const isFinal = i === cells.length - 1;
      if (isFinal) {
        if (!/^:?-{0,}:?$/.test(cell)) return null;
      } else if (!/^:?-+:?$/.test(cell)) {
        return null;
      }
    }
  } else {
    if (cells.length !== headerCount) return null;
    if (!cells.every((cell) => /^:?-+:?$/.test(cell))) return null;
  }

  const alignments = [];
  for (let i = 0; i < headerCount; i++) {
    const cell = cells[i] || '';
    const left = cell.startsWith(':');
    const right = cell.endsWith(':') && cell.length > 1;
    if (left && right) alignments.push('center');
    else if (right) alignments.push('right');
    else if (left) alignments.push('left');
    else alignments.push(null);
  }
  return alignments;
}

function isFenceStart(line) {
  const m = line.match(FENCE_RE);
  if (!m) return null;
  const char = m[1][0];
  const info = m[2];
  if (char === '`' && info.includes('`')) return null;
  return {
    char,
    len: m[1].length,
    lang: info.trim().split(/\s+/)[0].slice(0, 24),
  };
}

function parseHeading(line) {
  const m = line.match(HEADING_RE);
  if (!m || !m[2]) return null;
  const content = m[2].replace(/\s+#+\s*$/, '').trim();
  if (!content) return null;
  return { level: m[1].length, text: content };
}

function isTableStart(lines, idx) {
  if (idx + 1 >= lines.length) return false;
  const headerLine = lines[idx];
  if (!headerLine.includes('|')) return false;
  const headers = splitTableRow(headerLine);
  if (headers.length === 0) return false;
  return parseTableDelimiter(lines[idx + 1], headers.length, idx + 1 === lines.length - 1) !== null;
}

function isBlockStarter(lines, idx) {
  const line = lines[idx];
  return (
    Boolean(isFenceStart(line)) ||
    Boolean(parseHeading(line)) ||
    HR_RE.test(line) ||
    QUOTE_RE.test(line) ||
    LIST_RE.test(line) ||
    isTableStart(lines, idx)
  );
}

function parseList(lines, startIdx, baseIndent, ordered, depth) {
  const items = [];
  let idx = startIdx;
  let start = 1;

  while (idx < lines.length) {
    const line = lines[idx];

    if (/^\s*$/.test(line)) {
      let next = idx + 1;
      while (next < lines.length && /^\s*$/.test(lines[next])) next++;
      if (next >= lines.length) break;
      const nextMatch = lines[next].match(LIST_RE);
      if (!nextMatch) break;
      const nextIndent = measureIndent(nextMatch[1]);
      const nextOrdered = Boolean(nextMatch[3]);
      if (nextIndent < baseIndent || (nextIndent === baseIndent && nextOrdered !== ordered)) {
        break;
      }
      idx = next;
      continue;
    }

    if (HR_RE.test(line)) break;

    const match = line.match(LIST_RE);
    if (match) {
      const indent = measureIndent(match[1]);
      const itemOrdered = Boolean(match[3]);
      const itemText = match[4];

      if (indent < baseIndent) break;

      if (indent === baseIndent) {
        if (itemOrdered !== ordered) break;
        if (items.length === 0 && ordered) {
          start = Math.max(1, Number(match[3]) || 1);
        }
        items.push({ lines: [itemText], children: [] });
        idx++;
        continue;
      }

      if (items.length > 0 && depth < MAX_DEPTH) {
        const nested = parseList(lines, idx, indent, itemOrdered, depth + 1);
        items[items.length - 1].children.push(nested.list);
        idx = nested.nextIdx;
        continue;
      }

      if (items.length > 0) {
        items[items.length - 1].lines.push(line.trim());
        idx++;
        continue;
      }
      break;
    }

    if (isBlockStarter(lines, idx)) break;

    const leadingWs = line.match(/^([ \t]*)/)[1];
    if (items.length > 0 && measureIndent(leadingWs) > baseIndent) {
      items[items.length - 1].lines.push(line.trim());
      idx++;
      continue;
    }

    break;
  }

  return {
    list: { type: 'list', ordered, start, items },
    nextIdx: idx,
  };
}

function parseBlocks(source, depth = 0) {
  const lines = source.split('\n');
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (/^\s*$/.test(line)) {
      i++;
      continue;
    }

    const fence = isFenceStart(line);
    if (fence) {
      const codeLines = [];
      let closed = false;
      i++;
      while (i < lines.length) {
        const closeLine = lines[i];
        const endTrimmed = closeLine.replace(/^ {0,3}/, '').trimEnd();
        if (
          endTrimmed.length >= fence.len &&
          endTrimmed === fence.char.repeat(endTrimmed.length)
        ) {
          closed = true;
          i++;
          break;
        }
        codeLines.push(closeLine);
        i++;
      }
      blocks.push({
        type: 'code',
        lang: fence.lang,
        code: codeLines.join('\n'),
        closed,
      });
      continue;
    }

    const heading = parseHeading(line);
    if (heading) {
      blocks.push({ type: 'heading', level: heading.level, text: heading.text });
      i++;
      continue;
    }

    if (HR_RE.test(line)) {
      blocks.push({ type: 'hr' });
      i++;
      continue;
    }

    if (QUOTE_RE.test(line)) {
      const quoteLines = [];
      while (i < lines.length && QUOTE_RE.test(lines[i])) {
        quoteLines.push(lines[i].replace(QUOTE_RE, '$1'));
        i++;
      }
      const children =
        depth < MAX_DEPTH
          ? parseBlocks(quoteLines.join('\n'), depth + 1)
          : [{ type: 'paragraph', lines: quoteLines }];
      blocks.push({ type: 'blockquote', children });
      continue;
    }

    if (line.includes('|') && i + 1 < lines.length) {
      const headers = splitTableRow(line);
      const alignments =
        headers.length > 0
          ? parseTableDelimiter(lines[i + 1], headers.length, i + 1 === lines.length - 1)
          : null;
      if (alignments) {
        const rows = [];
        i += 2;
        while (i < lines.length) {
          const rowLine = lines[i];
          if (/^\s*$/.test(rowLine) || !rowLine.includes('|')) break;
          if (isFenceStart(rowLine) || parseHeading(rowLine) || QUOTE_RE.test(rowLine)) break;
          if (i === lines.length - 1 && rowLine.trim() === '|') {
            i++;
            break;
          }
          const rawCells = splitTableRow(rowLine);
          const normalizedRow = [];
          for (let c = 0; c < headers.length; c++) {
            normalizedRow.push(rawCells[c] ?? '');
          }
          rows.push(normalizedRow);
          i++;
        }
        blocks.push({ type: 'table', headers, alignments, rows });
        continue;
      }
    }

    const listMatch = line.match(LIST_RE);
    if (listMatch) {
      const baseIndent = measureIndent(listMatch[1]);
      const ordered = Boolean(listMatch[3]);
      const parsed = parseList(lines, i, baseIndent, ordered, depth);
      blocks.push(parsed.list);
      i = parsed.nextIdx;
      continue;
    }

    const paraLines = [line];
    i++;
    while (i < lines.length && !/^\s*$/.test(lines[i]) && !isBlockStarter(lines, i)) {
      paraLines.push(lines[i]);
      i++;
    }
    blocks.push({ type: 'paragraph', lines: paraLines });
  }

  return blocks;
}

function findClosingBackticks(str, start, count) {
  for (let i = start; i < str.length; i++) {
    if (str[i] === '`') {
      let run = 1;
      while (i + run < str.length && str[i + run] === '`') run++;
      if (run === count) return i;
      i += run - 1;
    }
  }
  return -1;
}

function findClosingMarker(str, start, marker) {
  const mLen = marker.length;
  for (let i = start; i <= str.length - mLen; i++) {
    const ch = str[i];
    if (ch === '\\' && i + 1 < str.length && ESCAPABLE.has(str[i + 1])) {
      i++;
      continue;
    }
    if (ch === '`') {
      let run = 1;
      while (i + run < str.length && str[i + run] === '`') run++;
      const close = findClosingBackticks(str, i + run, run);
      if (close === -1) return -1;
      i = close + run - 1;
      continue;
    }
    if (str.startsWith(marker, i) && i > start && !/\s/.test(str[i - 1])) {
      if (mLen === 1 && (str[i + 1] === '*' || str[i - 1] === '*')) {
        continue;
      }
      return i;
    }
  }
  return -1;
}

function pushTextWithBreaks(nodes, text, keyPrefix, nextKey) {
  if (!text) return;
  const parts = text.split('\n');
  for (let i = 0; i < parts.length; i++) {
    if (parts[i]) nodes.push(parts[i]);
    if (i < parts.length - 1) {
      nodes.push(<br key={`${keyPrefix}-br-${nextKey()}`} />);
    }
  }
}

function renderInline(str, keyPrefix = 'in', depth = 0) {
  if (!str) return null;
  if (depth >= MAX_DEPTH) return str;

  const nodes = [];
  let buf = '';
  let k = 0;
  const nextKey = () => k++;

  const flush = () => {
    if (buf) {
      pushTextWithBreaks(nodes, buf, keyPrefix, nextKey);
      buf = '';
    }
  };

  let i = 0;
  while (i < str.length) {
    const ch = str[i];

    if (ch === '\\' && i + 1 < str.length && ESCAPABLE.has(str[i + 1])) {
      buf += str[i + 1];
      i += 2;
      continue;
    }

    if (ch === '`') {
      let run = 1;
      while (i + run < str.length && str[i + run] === '`') run++;
      const close = findClosingBackticks(str, i + run, run);

      if (close !== -1) {
        flush();
        let code = str.slice(i + run, close);
        if (code.length >= 2 && code.startsWith(' ') && code.endsWith(' ') && !/^\s+$/.test(code)) {
          code = code.slice(1, -1);
        }
        nodes.push(
          <code key={`${keyPrefix}-c-${nextKey()}`} className="lt-inline-code">
            {code}
          </code>
        );
        i = close + run;
        continue;
      }

      const rest = str.slice(i + run);
      if (run <= 2 && rest.length > 0) {
        flush();
        const trimmedRest =
          run === 2 && rest.endsWith('`') && rest.length > 1 ? rest.slice(0, -1) : rest;
        nodes.push(
          <code key={`${keyPrefix}-cs-${nextKey()}`} className="lt-inline-code">
            {trimmedRest}
          </code>
        );
        i = str.length;
        continue;
      }

      buf += str.slice(i, i + run);
      i += run;
      continue;
    }

    if (ch === '*') {
      let run = 1;
      while (i + run < str.length && str[i + run] === '*') run++;
      const after = str[i + run];
      const canOpen = Boolean(after) && !/\s/.test(after);
      const prevChar = i > 0 ? str[i - 1] : '';

      if (run === 3 && canOpen) {
        const close = findClosingMarker(str, i + 3, '***');
        if (close !== -1) {
          flush();
          const inner = str.slice(i + 3, close);
          const id = nextKey();
          nodes.push(
            <strong key={`${keyPrefix}-bi-${id}`} className="lt-strong">
              <em className="lt-em">{renderInline(inner, `${keyPrefix}-bi-${id}`, depth + 1)}</em>
            </strong>
          );
          i = close + 3;
          continue;
        }
        if (!/[A-Za-z0-9]/.test(prevChar)) {
          let rest = str.slice(i + 3);
          if (rest.endsWith('**') && !rest.endsWith('\\**') && rest.length > 2) {
            rest = rest.slice(0, -2);
          } else if (rest.endsWith('*') && !rest.endsWith('\\*') && rest.length > 1) {
            rest = rest.slice(0, -1);
          }
          if (rest.trim()) {
            flush();
            const id = nextKey();
            nodes.push(
              <strong key={`${keyPrefix}-bis-${id}`} className="lt-strong">
                <em className="lt-em">{renderInline(rest, `${keyPrefix}-bis-${id}`, depth + 1)}</em>
              </strong>
            );
            i = str.length;
            continue;
          }
        }
      }

      if (run === 2 && canOpen) {
        const close = findClosingMarker(str, i + 2, '**');
        if (close !== -1) {
          flush();
          const inner = str.slice(i + 2, close);
          const id = nextKey();
          nodes.push(
            <strong key={`${keyPrefix}-b-${id}`} className="lt-strong">
              {renderInline(inner, `${keyPrefix}-b-${id}`, depth + 1)}
            </strong>
          );
          i = close + 2;
          continue;
        }
        if (!/[A-Za-z0-9]/.test(prevChar)) {
          let rest = str.slice(i + 2);
          if (rest.endsWith('*') && !rest.endsWith('\\*') && !rest.endsWith('**') && rest.length > 1) {
            rest = rest.slice(0, -1);
          }
          if (rest.trim()) {
            flush();
            const id = nextKey();
            nodes.push(
              <strong key={`${keyPrefix}-bs-${id}`} className="lt-strong">
                {renderInline(rest, `${keyPrefix}-bs-${id}`, depth + 1)}
              </strong>
            );
            i = str.length;
            continue;
          }
        }
      }

      if (run === 1 && canOpen && !/[0-9]/.test(prevChar)) {
        const close = findClosingMarker(str, i + 1, '*');
        if (close !== -1) {
          flush();
          const inner = str.slice(i + 1, close);
          const id = nextKey();
          nodes.push(
            <em key={`${keyPrefix}-i-${id}`} className="lt-em">
              {renderInline(inner, `${keyPrefix}-i-${id}`, depth + 1)}
            </em>
          );
          i = close + 1;
          continue;
        }
      }

      buf += str.slice(i, i + run);
      i += run;
      continue;
    }

    buf += ch;
    i++;
  }

  flush();
  return nodes;
}

async function copyTextToClipboard(value) {
  if (typeof navigator !== 'undefined' && navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(value);
    return;
  }
  if (typeof document === 'undefined') {
    throw new Error('Clipboard unavailable');
  }
  const textarea = document.createElement('textarea');
  textarea.value = value;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  textarea.style.pointerEvents = 'none';
  document.body.appendChild(textarea);
  textarea.select();
  const ok = document.execCommand && document.execCommand('copy');
  document.body.removeChild(textarea);
  if (!ok) throw new Error('Copy command failed');
}

function CodeBlock({ lang, code }) {
  const [status, setStatus] = useState('idle');
  const timerRef = useRef(null);
  const buttonRef = useRef(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, []);

  const handleCopy = async () => {
    if (!code) return;
    if (timerRef.current) clearTimeout(timerRef.current);
    try {
      await copyTextToClipboard(code);
      setStatus('copied');
    } catch {
      setStatus('error');
    } finally {
      if (buttonRef.current && document.activeElement !== buttonRef.current) {
        buttonRef.current.focus();
      }
      timerRef.current = setTimeout(() => setStatus('idle'), 2000);
    }
  };

  const regionLabel = lang ? `${lang} 代码块` : '代码块';
  const codeLabel = lang ? `${lang} 代码内容` : '代码内容';
  const buttonText = status === 'copied' ? '已复制' : status === 'error' ? '复制失败' : '复制';
  const buttonAriaLabel =
    status === 'copied'
      ? '已复制代码'
      : status === 'error'
        ? '复制失败，请手动选择代码'
        : lang
          ? `复制 ${lang} 代码`
          : '复制代码';
  const liveMessage =
    status === 'copied'
      ? '代码已复制到剪贴板'
      : status === 'error'
        ? '复制失败，请手动选择代码'
        : '';

  return (
    <div className="lt-code-block" role="region" aria-label={regionLabel}>
      <div className="lt-code-header">
        <span className="lt-code-lang">{lang || '代码'}</span>
        <button
          ref={buttonRef}
          type="button"
          className={`lt-copy-btn${status === 'copied' ? ' is-copied' : status === 'error' ? ' is-error' : ''}`}
          onClick={handleCopy}
          disabled={!code}
          aria-label={buttonAriaLabel}
        >
          {status === 'copied' ? (
            <svg
              className="lt-icon"
              viewBox="0 0 16 16"
              width="14"
              height="14"
              aria-hidden="true"
              focusable="false"
            >
              <path
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                d="M3 8.5 6.5 12 13 4.5"
              />
            </svg>
          ) : (
            <svg
              className="lt-icon"
              viewBox="0 0 16 16"
              width="14"
              height="14"
              aria-hidden="true"
              focusable="false"
            >
              <rect
                x="5.5"
                y="5.5"
                width="8"
                height="8"
                rx="1.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
              />
              <path
                d="M3.5 10.5H3a1.5 1.5 0 0 1-1.5-1.5V3A1.5 1.5 0 0 1 3 1.5h6A1.5 1.5 0 0 1 10.5 3v.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
          )}
          <span>{buttonText}</span>
        </button>
        <span className="lt-sr-only" role="status" aria-live="polite">
          {liveMessage}
        </span>
      </div>
      <pre className="lt-pre" tabIndex={0} aria-label={codeLabel}>
        <code className="lt-code">{code}</code>
      </pre>
    </div>
  );
}

function renderList(listBlock, keyPrefix) {
  const Tag = listBlock.ordered ? 'ol' : 'ul';
  const props = {
    className: listBlock.ordered ? 'lt-list lt-ol' : 'lt-list lt-ul',
  };
  if (listBlock.ordered && listBlock.start > 1) {
    props.start = listBlock.start;
  }

  return (
    <Tag key={keyPrefix} {...props}>
      {listBlock.items.map((item, idx) => {
        const itemKey = `${keyPrefix}-li-${idx}`;
        return (
          <li key={itemKey} className="lt-list-item">
            {renderInline(item.lines.join('\n'), itemKey)}
            {item.children.map((child, cIdx) => renderList(child, `${itemKey}-sub-${cIdx}`))}
          </li>
        );
      })}
    </Tag>
  );
}

function renderBlock(block, key) {
  switch (block.type) {
    case 'heading': {
      const Tag = `h${block.level}`;
      return (
        <Tag key={key} className={`lt-heading lt-h${block.level}`}>
          {renderInline(block.text, key)}
        </Tag>
      );
    }
    case 'paragraph':
      return (
        <p key={key} className="lt-p">
          {renderInline(block.lines.join('\n'), key)}
        </p>
      );
    case 'code':
      return <CodeBlock key={key} lang={block.lang} code={block.code} />;
    case 'list':
      return renderList(block, key);
    case 'blockquote':
      return (
        <blockquote key={key} className="lt-blockquote" aria-label="引用内容">
          {block.children.map((child, idx) => renderBlock(child, `${key}-q-${idx}`))}
        </blockquote>
      );
    case 'table':
      return (
        <div key={key} className="lt-table-wrap" role="region" aria-label="数据表格" tabIndex={0}>
          <table className="lt-table">
            <thead className="lt-thead">
              <tr className="lt-tr">
                {block.headers.map((cell, ci) => (
                  <th
                    key={`${key}-th-${ci}`}
                    scope="col"
                    className={`lt-th${block.alignments[ci] ? ` lt-align-${block.alignments[ci]}` : ''}`}
                  >
                    {renderInline(cell, `${key}-th-${ci}`)}
                  </th>
                ))}
              </tr>
            </thead>
            {block.rows.length > 0 && (
              <tbody className="lt-tbody">
                {block.rows.map((row, ri) => (
                  <tr key={`${key}-tr-${ri}`} className="lt-tr">
                    {row.map((cell, ci) => (
                      <td
                        key={`${key}-td-${ri}-${ci}`}
                        className={`lt-td${block.alignments[ci] ? ` lt-align-${block.alignments[ci]}` : ''}`}
                      >
                        {renderInline(cell, `${key}-td-${ri}-${ci}`)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            )}
          </table>
        </div>
      );
    case 'hr':
      return <hr key={key} className="lt-hr" />;
    default:
      return null;
  }
}

export default function LessonText({ text = '' } = {}) {
  const normalized = useMemo(() => {
    if (text == null) return '';
    return String(text).replace(/\r\n?/g, '\n');
  }, [text]);

  const blocks = useMemo(() => {
    if (!normalized.trim()) return [];
    return parseBlocks(normalized);
  }, [normalized]);

  return (
    <div className="lesson-text">
      {blocks.map((block, idx) => renderBlock(block, `b-${idx}`))}
    </div>
  );
}
