/**
 * 从 DSH 的凭据文件里读一个 ref 值（只在配置了直连端点、又没显式给 apiKey 时用到）。
 * 故意不用 YAML 库：只需要一个扁平的 `refs:` 映射，正则足够，也不会因为格式小改就崩。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

/** @param name ref 名，例如 DEEPSEEK_API_KEY @returns 值；读不到返回空串 */
export function readDshCredential(name, home = os.homedir()) {
  if (typeof name !== 'string' || name === '') return ''
  try {
    const text = fs.readFileSync(path.join(home, '.dsh', '.credentials.yaml'), 'utf8')
    const lines = text.split('\n')
    const start = lines.findIndex((line) => /^refs:\s*$/.test(line))
    if (start < 0) return ''
    for (let i = start + 1; i < lines.length; i += 1) {
      const line = lines[i]
      if (/^\S/.test(line)) break // 回到顶层，refs 段结束
      const match = line.match(/^\s+([A-Za-z0-9_]+):\s*(.+?)\s*$/)
      if (match === null) continue
      if (match[1] !== name) continue
      const raw = match[2].replace(/^['"]|['"]$/g, '')
      return raw
    }
    return ''
  } catch {
    return ''
  }
}
