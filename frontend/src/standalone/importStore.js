import { useSyncExternalStore } from 'react'
import { localDateString } from '../api/client.js'
import { discardPrefetchedPracticeSession } from '../state/practiceStore.js'
import { getEngine } from './engine/index.js'
import { createImportController } from './import/importController.js'
import { readMaterialFile } from './import/index.js'

/* 整个 app 只有一个导入流程：材料页卸载再挂载，看到的仍是同一次导入。 */
export const importController = createImportController({
  engine: getEngine(),
  readFile: readMaterialFile,
  localDate: () => localDateString(),
  // 新材料或替换后的材料会改变下一组题，预取的那组作废。
  onMaterialsChanged: discardPrefetchedPracticeSession,
})

export function useImportState() {
  return useSyncExternalStore(importController.subscribe, importController.getState)
}
