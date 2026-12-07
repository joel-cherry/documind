"""
Create the sample benchmark document: data/sample_docs/greenleaf_handbook.pdf

The organisation is FICTIONAL on purpose: Gemini cannot know these facts from
its training data, so a correct answer proves that retrieval worked.

Run from the project root:  python scripts/create_sample_pdf.py
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "sample_docs" / "greenleaf_handbook.pdf"

PAGES = [
    (
        "1. Welcome to GreenLeaf",
        "GreenLeaf Urban Farming Cooperative is a member-run organisation that turns unused city "
        "spaces into productive gardens. The cooperative was founded in 2014 in the Maplewood "
        "riverside district by 12 founding members who wanted affordable access to fresh food.\n\n"
        "Today the cooperative has 340 active members and operates three growing sites: the Elm "
        "Street Garden, the Harbor Rooftop Farm and the Westfield Greenhouse. Together the three "
        "sites cover about 1.8 hectares.\n\n"
        "Our mission is to grow food locally, teach sustainable growing methods and build a "
        "friendly community of neighbours. This handbook explains the rules that every member "
        "agrees to follow. Please read it carefully and keep it for future reference.",
    ),
    (
        "2. Membership and Fees",
        "There are three membership types. A standard membership costs EUR 60 per year. Students "
        "and seniors over 65 pay a reduced fee of EUR 30 per year. A family membership costs EUR 95 "
        "per year and covers up to four people living in the same household.\n\n"
        "Annual fees must be paid by 31 March each year. Members who pay after this date are charged "
        "a late fee of EUR 10. New members can request a full refund within 14 days of joining.\n\n"
        "Every member must contribute 8 volunteer hours per quarter to shared tasks such as path "
        "maintenance, composting and event preparation. Volunteer hours are recorded in the "
        "logbook kept in the main tool shed of each site.",
    ),
    (
        "3. Plot Allocation",
        "Each standard plot measures 2 metres by 4 metres. Plots are allocated from a waiting list "
        "in the order in which applications are received. A household may hold a maximum of two "
        "plots at the same time.\n\n"
        "Plot inspections take place on the first Saturday of each month. A plot that is left "
        "uncultivated for 6 consecutive weeks receives a written warning. If the plot is still "
        "neglected after a second warning, it is reassigned to the next person on the waiting list.\n\n"
        "Members may not build permanent structures such as sheds or concrete paths on their plots. "
        "Raised beds made from untreated wood are allowed.",
    ),
    (
        "4. Opening Hours and Access",
        "The Elm Street Garden is open from 6:00 to 21:00 between April and September, and from "
        "8:00 to 18:00 between October and March.\n\n"
        "The Harbor Rooftop Farm can only be entered with a personal key card. Key cards are issued "
        "by the site coordinator against a refundable deposit of EUR 15.\n\n"
        "The Westfield Greenhouse is open on weekdays from 7:00 to 19:00 and on Saturdays from 9:00 "
        "to 13:00. The greenhouse is closed on Sundays.\n\n"
        "Members can borrow tools from the tool library. Tools may be borrowed for up to 7 days and "
        "must be cleaned before they are returned.",
    ),
    (
        "5. Water and Composting",
        "Each site collects rainwater in storage tanks with a combined capacity of 12,000 litres. "
        "Members should use rainwater first and tap water only when the tanks are empty. During a "
        "level 2 water restriction announced by the city, the use of hoses is banned and plants must "
        "be watered with watering cans.\n\n"
        "GreenLeaf uses a three-bin composting system. Fruit and vegetable scraps, coffee grounds and "
        "garden clippings can be composted. Meat, dairy products and diseased plants must never be "
        "added to the compost bins.\n\n"
        "The compost is turned every second Sunday by the Compost Team. Finished compost is shared "
        "equally among all plot holders each spring.",
    ),
    (
        "6. Pest Management",
        "GreenLeaf follows strictly organic growing practices. Synthetic pesticides and synthetic "
        "fertilisers are prohibited at all sites.\n\n"
        "The approved pest control products are neem oil, insecticidal soap and diatomaceous earth. "
        "Members are encouraged to use companion planting, for example growing marigolds next to "
        "tomatoes.\n\n"
        "Every May the cooperative releases ladybirds in the Westfield Greenhouse to control aphids. "
        "Any serious pest or plant disease problem must be reported to the Plant Health Officer, "
        "Dr. Amara Osei, who will advise on treatment.",
    ),
    (
        "7. Health and Safety",
        "All new members must attend a safety induction within their first 30 days of membership. "
        "The induction covers safe tool use, lifting techniques and emergency procedures.\n\n"
        "Children under 12 must be supervised by an adult at all times. First aid kits are located "
        "at the entrance of every site, next to the notice board.\n\n"
        "Power tools such as hedge trimmers and rotavators may only be used after completing a "
        "3-hour power tool certification course. Any accident or injury must be reported to the "
        "site coordinator by filing an incident report within 24 hours.",
    ),
    (
        "8. Governance and Events",
        "The cooperative is governed by a board of 7 members who are elected for two-year terms. "
        "The General Assembly of all members is held once a year in November. Decisions at the "
        "General Assembly require a quorum of 20 percent of members.\n\n"
        "The most popular community events are the seed swap in February and the harvest festival, "
        "which takes place on the last Saturday of September.\n\n"
        "Questions about this handbook can be sent by email to the membership office. The office "
        "answers all enquiries within five working days.",
    ),
]


def build_pdf(output: Path = OUTPUT) -> Path:
    doc = pymupdf.open()
    for number, (title, body) in enumerate(PAGES, start=1):
        page = doc.new_page()  # A4-ish default size (595 x 842 points)
        page.insert_text((60, 60), "GreenLeaf Urban Farming Cooperative - Member Handbook", fontsize=9)
        page.insert_text((60, 100), title, fontsize=16)
        overflow = page.insert_textbox(pymupdf.Rect(60, 120, 535, 780), body, fontsize=11, lineheight=1.4)
        if overflow < 0:
            raise RuntimeError(f"Text did not fit on page {number}")
        page.insert_text((290, 810), str(number), fontsize=9)
    doc.set_metadata({"title": "GreenLeaf Member Handbook (fictional sample)", "author": "DocuMind"})
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    doc.close()
    return output


if __name__ == "__main__":
    print(f"Created {build_pdf()}")
