/** 导入失败、而且原因可以直接告诉用户的错误。message 是给用户看的中文说明。 */
export class ImportError extends Error {
  constructor(message) {
    super(message)
    this.name = 'ImportError'
  }
}

// 解码或解压时字符串、数组超出浏览器的上限（RangeError）时的说明。
export const TOO_LARGE_TO_READ_MESSAGE = '文件内容太大，手机上读不下，请拆成几份再导入。'
