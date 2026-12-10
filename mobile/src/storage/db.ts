/**
 * Zero-dependency IndexedDB wrapper with automatic in-memory fallback (for Vitest/Node & restricted environments).
 * Stores custom user yarns (YAML), custom user patches (CSV), and UI/row-tracker state offline.
 */

export type StoreName = "yarns" | "patches" | "kv";

export interface StoredYarnRow {
  readonly id: string;
  readonly name: string;
  readonly yaml: string;
  readonly updatedAt: number;
}

export interface StoredPatchRow {
  readonly id: string;
  readonly name: string;
  readonly csv: string;
  readonly updatedAt: number;
}

export interface StoredKvRow {
  readonly key: string;
  readonly value: unknown;
}

export interface KeitoDbAdapter {
  getAll<T>(store: StoreName): Promise<T[]>;
  get<T>(store: StoreName, key: string): Promise<T | undefined>;
  put<T extends { id?: string; key?: string }>(store: StoreName, value: T): Promise<void>;
  delete(store: StoreName, key: string): Promise<void>;
  clear(store: StoreName): Promise<void>;
}

const DB_NAME = "keito-mobile-db";
const DB_VERSION = 1;

/**
 * In-memory fallback adapter matching the exact async IndexedDB contract.
 */
export class MemoryDbAdapter implements KeitoDbAdapter {
  private readonly stores: Record<StoreName, Map<string, unknown>> = {
    yarns: new Map(),
    patches: new Map(),
    kv: new Map(),
  };

  async getAll<T>(store: StoreName): Promise<T[]> {
    return Array.from(this.stores[store].values()) as T[];
  }

  async get<T>(store: StoreName, key: string): Promise<T | undefined> {
    return this.stores[store].get(key) as T | undefined;
  }

  async put<T extends { id?: string; key?: string }>(store: StoreName, value: T): Promise<void> {
    const k = store === "kv" ? value.key : value.id;
    if (!k) throw new Error(`Missing key for store '${store}'`);
    this.stores[store].set(k, structuredClone(value));
  }

  async delete(store: StoreName, key: string): Promise<void> {
    this.stores[store].delete(key);
  }

  async clear(store: StoreName): Promise<void> {
    this.stores[store].clear();
  }
}

class IndexedDbAdapter implements KeitoDbAdapter {
  private dbPromise: Promise<IDBDatabase> | null = null;

  private open(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("yarns")) {
          db.createObjectStore("yarns", { keyPath: "id" });
        }
        if (!db.objectStoreNames.contains("patches")) {
          db.createObjectStore("patches", { keyPath: "id" });
        }
        if (!db.objectStoreNames.contains("kv")) {
          db.createObjectStore("kv", { keyPath: "key" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error("Failed to open IndexedDB"));
    });
    return this.dbPromise;
  }

  async getAll<T>(store: StoreName): Promise<T[]> {
    const db = await this.open();
    return new Promise<T[]>((resolve, reject) => {
      const tx = db.transaction(store, "readonly");
      const req = tx.objectStore(store).getAll();
      req.onsuccess = () => resolve((req.result as T[]) ?? []);
      req.onerror = () => reject(req.error ?? new Error(`IndexedDB getAll(${store}) failed`));
    });
  }

  async get<T>(store: StoreName, key: string): Promise<T | undefined> {
    const db = await this.open();
    return new Promise<T | undefined>((resolve, reject) => {
      const tx = db.transaction(store, "readonly");
      const req = tx.objectStore(store).get(key);
      req.onsuccess = () => resolve(req.result as T | undefined);
      req.onerror = () => reject(req.error ?? new Error(`IndexedDB get(${store}, ${key}) failed`));
    });
  }

  async put<T extends { id?: string; key?: string }>(store: StoreName, value: T): Promise<void> {
    const db = await this.open();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(store, "readwrite");
      tx.objectStore(store).put(value);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error(`IndexedDB put(${store}) failed`));
    });
  }

  async delete(store: StoreName, key: string): Promise<void> {
    const db = await this.open();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(store, "readwrite");
      tx.objectStore(store).delete(key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error(`IndexedDB delete(${store}, ${key}) failed`));
    });
  }

  async clear(store: StoreName): Promise<void> {
    const db = await this.open();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(store, "readwrite");
      tx.objectStore(store).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error(`IndexedDB clear(${store}) failed`));
    });
  }
}

export function createDefaultDbAdapter(): KeitoDbAdapter {
  if (typeof indexedDB !== "undefined") {
    try {
      return new IndexedDbAdapter();
    } catch {
      return new MemoryDbAdapter();
    }
  }
  return new MemoryDbAdapter();
}
