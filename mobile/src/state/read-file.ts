import { File } from 'expo-file-system';

export const readFile = async (uri: string): Promise<ArrayBuffer> => {
  const bytes = await new File(uri).bytes();
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
};
