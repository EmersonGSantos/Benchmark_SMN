from scapy.all import rdpcap
packets = rdpcap("synthetic_traffic_1500.pcap")
with open("synthetic_traffic.csv", "w") as f:
    f.write("length,protocol,label\n")
    for pkt in packets:
        length = pkt.len if pkt.len else len(pkt)
        proto = pkt.proto if hasattr(pkt, "proto") else 255  # Default to 255 if unknown
        label = "normal"  # Infer label based on packet type (customize logic)
        if TCP in pkt and pkt[TCP].flags.S: label = "syn_flood"
        elif UDP in pkt: label = "udp_flood"
        f.write(f"{length},{proto},{label}\n")
        