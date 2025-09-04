from scapy.all import *
import random

# Define label probabilities and associated packet characteristics
labels = [
    ("normal", 0.40),      # 40% normal traffic
    ("dos", 0.15),         # 15% denial of service
    ("spoof", 0.10),       # 10% spoofed traffic
    ("scan", 0.10),        # 10% port/scan activity
    ("ddos", 0.05),        # 5% distributed dos
    ("udp_flood", 0.05),   # 5% udp flood
    ("syn_flood", 0.05),   # 5% syn flood
    ("injection", 0.03),   # 3% code injection
    ("port_scan", 0.03),   # 3% port scan
    ("malware", 0.02),     # 2% malware
    ("brute_force", 0.02)  # 2% brute force
]

# Function to generate a packet based on label
def generate_packet(label):
    length = random.randint(64, 1500)  # Vary packet size
    src_port = random.randint(1024, 65535)
    dst_port = random.randint(1, 65535)

    if label in ["dos", "ddos", "udp_flood", "syn_flood"]:
        # Malicious traffic with higher frequency ports
        proto = random.choice([1, 6, 17])  # ICMP, TCP, UDP
        if proto == 6 and label == "syn_flood":
            packet = IP(dst="192.168.1.1")/TCP(dport=dst_port, sport=src_port, flags="S")
        elif proto == 17 and label == "udp_flood":
            packet = IP(dst="192.168.1.1")/UDP(dport=dst_port, sport=src_port)
        else:
            packet = IP(dst="192.168.1.1")/ICMP()
    elif label in ["spoof", "injection"]:
        # Spoofed or injected traffic
        proto = 255  # Unknown protocol
        packet = IP(dst="192.168.1.1", src="10.0.0." + str(random.randint(1, 255)))/Raw(load="X" * (length - 20))
    elif label in ["scan", "port_scan"]:
        # Scanning traffic
        proto = 6  # TCP
        packet = IP(dst="192.168.1.1")/TCP(dport=dst_port, sport=src_port, flags="S")
    elif label == "malware":
        # Malware traffic
        proto = random.choice([6, 17])
        packet = IP(dst="192.168.1.1")/TCP(dport=dst_port, sport=src_port)/Raw(load="MALWARE_DATA")
    elif label == "brute_force":
        # Brute force (repeated login attempts)
        proto = 6
        packet = IP(dst="192.168.1.1")/TCP(dport=22, sport=src_port)  # SSH port
    else:  # normal
        # Normal traffic
        proto = random.choice([6, 17])  # TCP or UDP
        packet = IP(dst="192.168.1.1")/TCP(dport=80, sport=src_port) if proto == 6 else IP(dst="192.168.1.1")/UDP(dport=53, sport=src_port)

    # Adjust packet length
    packet.len = length
    return packet, length, proto, label

# Generate 1500 packets
packets = []
for _ in range(1500):
    label = random.choices([l[0] for l in labels], weights=[l[1] for l in labels])[0]
    packet, length, proto, label = generate_packet(label)
    packets.append(packet)

# Save to pcap file

wrpcap("synthetic_traffic_1500.pcap", packets)

print("Generated 1500 packets and saved to synthetic_traffic_1500.pcap")
