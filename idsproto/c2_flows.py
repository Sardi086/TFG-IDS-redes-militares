"""C2 (parte 2): extracción de flujos bidireccionales desde un PCAP, sin dependencias externas.

Es una implementación de referencia, pensada para el laboratorio (capturas pequeñas). Calcula un
SUBCONJUNTO de las características de CICFlowMeter con nombres compatibles, pero NO es idéntica a ella:
las longitudes se miden sobre la carga útil de transporte y el cierre de flujo se hace solo por
temporizador. Para capturas grandes o para comparar con los datasets públicos se recomienda
CICFlowMeter o Zeek y cargar su CSV con datasets.load_cic_csvs.

Solo IPv4 y formato PCAP clásico (para pcapng: editcap -F pcap entrada.pcapng salida.pcap).
"""
import socket
import struct

import numpy as np
import pandas as pd


def iter_pcap(path):
    with open(path, "rb") as f:
        hdr = f.read(24)
        if len(hdr) < 24:
            raise ValueError("Fichero PCAP demasiado corto")
        magic = hdr[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            e = "<"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            e = ">"
        else:
            raise ValueError("Formato no soportado (¿pcapng?). Conviértelo con: editcap -F pcap in.pcapng out.pcap")
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        link = struct.unpack(e + "I", hdr[20:24])[0]
        while True:
            ph = f.read(16)
            if len(ph) < 16:
                break
            ts_s, ts_f, incl, _orig = struct.unpack(e + "IIII", ph)
            data = f.read(incl)
            if len(data) < incl:
                break
            yield ts_s + ts_f / (1e9 if nano else 1e6), link, data


def parse_ipv4(link, data):
    """Devuelve (src, dst, sport, dport, proto, payload, header_len, tcp_flags, window) o None."""
    if link == 1:  # Ethernet
        if len(data) < 14:
            return None
        etype = struct.unpack("!H", data[12:14])[0]
        off = 14
        while etype in (0x8100, 0x88A8):  # VLAN
            if len(data) < off + 4:
                return None
            etype = struct.unpack("!H", data[off + 2:off + 4])[0]
            off += 4
        if etype != 0x0800:
            return None
    elif link == 113:  # Linux cooked
        if len(data) < 16 or struct.unpack("!H", data[14:16])[0] != 0x0800:
            return None
        off = 16
    elif link == 101:  # IP crudo
        off = 0
    else:
        return None
    ip = data[off:]
    if len(ip) < 20 or ip[0] >> 4 != 4:
        return None
    ihl = (ip[0] & 0x0F) * 4
    total = struct.unpack("!H", ip[2:4])[0]
    proto = ip[9]
    src, dst = socket.inet_ntoa(ip[12:16]), socket.inet_ntoa(ip[16:20])
    l4 = ip[ihl:total] if total >= ihl else ip[ihl:]
    if proto == 6 and len(l4) >= 20:
        sport, dport = struct.unpack("!HH", l4[:4])
        doff = (l4[12] >> 4) * 4
        return src, dst, sport, dport, proto, max(0, len(l4) - doff), ihl + doff, l4[13], struct.unpack("!H", l4[14:16])[0]
    if proto == 17 and len(l4) >= 8:
        sport, dport = struct.unpack("!HH", l4[:4])
        return src, dst, sport, dport, proto, max(0, len(l4) - 8), ihl + 8, 0, 0
    if proto == 1 and len(l4) >= 8:
        return src, dst, 0, 0, proto, max(0, len(l4) - 8), ihl + 8, 0, 0
    return None


def _st(a):
    if len(a) == 0:
        return 0.0, 0.0, 0.0, 0.0
    a = np.asarray(a, dtype=float)
    return float(a.max()), float(a.min()), float(a.mean()), float(a.std())


class _Flow:
    def __init__(self, src, sport, dst, dport, proto, ts):
        self.src, self.sport, self.dst, self.dport, self.proto, self.start = src, sport, dst, dport, proto, ts
        self.ts_all, self.ts_f, self.ts_b = [], [], []
        self.len_f, self.len_b = [], []
        self.hdr_f = self.hdr_b = 0
        self.flags = {"FIN": 0, "SYN": 0, "RST": 0, "PSH": 0, "ACK": 0, "URG": 0}
        self.psh_f = 0
        self.win_f = self.win_b = None

    def add(self, ts, fwd, payload, hdr, flags, win):
        self.ts_all.append(ts)
        (self.ts_f if fwd else self.ts_b).append(ts)
        (self.len_f if fwd else self.len_b).append(payload)
        if fwd:
            self.hdr_f += hdr
            if self.win_f is None and self.proto == 6:
                self.win_f = win
            self.psh_f += 1 if flags & 0x08 else 0
        else:
            self.hdr_b += hdr
            if self.win_b is None and self.proto == 6:
                self.win_b = win
        for name, bit in (("FIN", 0x01), ("SYN", 0x02), ("RST", 0x04), ("PSH", 0x08), ("ACK", 0x10), ("URG", 0x20)):
            if flags & bit:
                self.flags[name] += 1

    def to_row(self):
        dur = max(self.ts_all) - min(self.ts_all)
        dur_us = dur * 1e6
        allp = self.len_f + self.len_b
        tot_b = sum(allp)
        iat = np.diff(sorted(self.ts_all)) * 1e6 if len(self.ts_all) > 1 else np.array([])
        iat_f = np.diff(self.ts_f) * 1e6 if len(self.ts_f) > 1 else np.array([])
        iat_b = np.diff(self.ts_b) * 1e6 if len(self.ts_b) > 1 else np.array([])
        fmax, fmin, fmean, fstd = _st(self.len_f)
        bmax, bmin, bmean, bstd = _st(self.len_b)
        pmax, pmin, pmean, pstd = _st(allp)
        im, imin, imean, istd = _st(iat)
        row = {
            "src_ip": self.src, "dst_ip": self.dst, "src_port": self.sport, "ts": self.start,
            "Destination Port": self.dport, "Protocol": self.proto, "Flow Duration": dur_us,
            "Total Fwd Packets": len(self.len_f), "Total Backward Packets": len(self.len_b),
            "Total Length of Fwd Packets": sum(self.len_f), "Total Length of Bwd Packets": sum(self.len_b),
            "Fwd Packet Length Max": fmax, "Fwd Packet Length Min": fmin, "Fwd Packet Length Mean": fmean, "Fwd Packet Length Std": fstd,
            "Bwd Packet Length Max": bmax, "Bwd Packet Length Min": bmin, "Bwd Packet Length Mean": bmean, "Bwd Packet Length Std": bstd,
            "Flow Bytes/s": tot_b / dur if dur > 0 else 0.0, "Flow Packets/s": len(allp) / dur if dur > 0 else 0.0,
            "Flow IAT Mean": imean, "Flow IAT Std": istd, "Flow IAT Max": im, "Flow IAT Min": imin,
            "Fwd IAT Total": float(iat_f.sum()), "Fwd IAT Mean": float(iat_f.mean()) if len(iat_f) else 0.0,
            "Fwd IAT Max": float(iat_f.max()) if len(iat_f) else 0.0,
            "Bwd IAT Total": float(iat_b.sum()), "Bwd IAT Mean": float(iat_b.mean()) if len(iat_b) else 0.0,
            "Bwd IAT Max": float(iat_b.max()) if len(iat_b) else 0.0,
            "Fwd PSH Flags": self.psh_f, "Fwd Header Length": self.hdr_f, "Bwd Header Length": self.hdr_b,
            "Fwd Packets/s": len(self.len_f) / dur if dur > 0 else 0.0, "Bwd Packets/s": len(self.len_b) / dur if dur > 0 else 0.0,
            "Min Packet Length": pmin, "Max Packet Length": pmax, "Packet Length Mean": pmean, "Packet Length Std": pstd,
            "Packet Length Variance": pstd ** 2,
            "FIN Flag Count": self.flags["FIN"], "SYN Flag Count": self.flags["SYN"], "RST Flag Count": self.flags["RST"],
            "PSH Flag Count": self.flags["PSH"], "ACK Flag Count": self.flags["ACK"], "URG Flag Count": self.flags["URG"],
            "Down/Up Ratio": (len(self.len_b) // len(self.len_f)) if self.len_f else 0,
            "Average Packet Size": tot_b / len(allp) if allp else 0.0,
            "Init_Win_bytes_forward": self.win_f or 0, "Init_Win_bytes_backward": self.win_b or 0,
        }
        return row


def extract_flows(pcap_path, flow_timeout=120.0) -> pd.DataFrame:
    """Agrega los paquetes del PCAP en flujos bidireccionales (5-tupla) con temporizador de flujo."""
    finished, active = [], {}
    for ts, link, data in iter_pcap(pcap_path):
        p = parse_ipv4(link, data)
        if p is None:
            continue
        src, dst, sp, dp, proto, payload, hdr, flags, win = p
        k1, k2 = (src, sp, dst, dp, proto), (dst, dp, src, sp, proto)
        key = k1 if k1 in active else (k2 if k2 in active else None)
        if key is not None and ts - active[key].start > flow_timeout:
            finished.append(active.pop(key))
            key = None
        if key is None:
            key = k1
            active[key] = _Flow(src, sp, dst, dp, proto, ts)
        fl = active[key]
        fl.add(ts, src == fl.src and sp == fl.sport, payload, hdr, flags, win)
    finished.extend(active.values())
    if not finished:
        return pd.DataFrame()
    df = pd.DataFrame([f.to_row() for f in finished]).sort_values("ts").reset_index(drop=True)
    return df
