"""
Six pairs of short documents on the same subject, written separately: other order, other words, other layout. Written by
hand, so what differs is known. `tune` pairs may be looked at while improving compare; `test` pairs only score it.
pool, supply, clinic and survey were test pairs until 11 Dec 2026, when their first run (10 of 14 found, 3 invented rows)
showed passages being left out; the fix was made with them in view, so fresh test pairs were written.

differs   both documents cover it and disagree        (key: what a row about it mentions; a / b: each side's value)
only_a/b  one document covers it
Everything else the two say is the same fact in other words: a row about it is an invented difference.
"""

PAIRS = [
    {"id": "leave", "set": "tune", "a_name": "Leave and Absence Rules", "b_name": "Time Off Guide",
     "a": """Northfield Council: Leave and Absence Rules

Annual holiday. Every full-time member of staff receives 25 days of paid holiday in each calendar year, on top of public holidays. Part-time staff receive the same amount in proportion to their hours. Holiday is requested through the online system at least two weeks before it begins, and the line manager answers within three working days. Up to five unused days may be carried into the following year; they expire on 31 March.

Sickness. An employee who is ill telephones the line manager before 9 a.m. on the first day. A doctor's certificate is needed from the fourth day of absence. Sick pay is the full salary for the first eight weeks and half salary for the eight weeks after that.

Parents. Mothers may take 26 weeks of maternity leave on full pay. Fathers and partners may take three weeks of paid leave within six months of the birth.

Other absences. Staff may take three days of paid leave after the death of a close relative. Jury service is paid in full. Unpaid leave of up to one month can be granted by the head of department. Working from home on the day before or after a holiday is not permitted.""",
     "b": """Time Off at Northfield: A Guide for Staff

If you are unwell
Ring your manager by nine in the morning on day one. You only have to send us a medical note once you have been away for a full week: from the eighth day we must have one. For eight weeks we keep paying you everything you normally earn, and for the eight weeks that follow we pay half.

Holidays
You get 28 paid days each year if you work full time, and bank holidays are extra. Colleagues with shorter hours get a share that matches the hours they work. Put your request in the online system no later than a fortnight before your first day off; your manager has three working days to reply. You may move as many as ten leftover days into the next year, provided you use them by the end of March.

New babies
Maternity leave lasts 26 weeks and is paid in full. The other parent gets four paid weeks, to be used in the six months after the baby arrives.

Everything else
When someone close to you dies you can have five days off with pay. If you are called to serve on a jury, your pay is not affected. Your head of department can agree to as much as a month without pay. After ten years of service you may ask for a three-month sabbatical.""",
     "differs": [("holiday days", r"holiday|annual|paid days|leave entitle", r"25", r"28"),
                 ("carry over", r"carr|unused|leftover|next year|following year", r"five|\b5\b", r"\bten\b|\b10\b"),
                 ("medical note", r"medical|doctor|certificate|sick", r"fourth|\b4", r"eighth|\b8|week"),
                 ("partner leave", r"partner|father|parent", r"three|\b3\b", r"four|\b4\b"),
                 ("bereavement", r"death|bereave|dies|relative|close", r"three|\b3\b", r"five|\b5\b")],
     "only_a": [("no home working beside holidays", r"working from home|home working|remote")],
     "only_b": [("sabbatical", r"sabbatical")]},

    {"id": "warranty", "set": "tune", "a_name": "Makers Guarantee", "b_name": "Shop Leaflet",
     "a": """Tessaro Laptops: Manufacturer's Guarantee

1. Length of cover. We guarantee this laptop against faults in materials and workmanship for 24 months, counted from the date on your receipt. The battery is guaranteed for 12 months.
2. What we do. If a covered fault appears we repair the machine free of charge. If it cannot be repaired within 30 days, we replace it with an equal or better model. Replaced parts become our property.
3. What is left out. Damage from drops, liquids or lightning is excluded. So is any machine opened by someone other than an approved repairer. Cosmetic marks are excluded.
4. Making a claim. Register the laptop on our website within 60 days of buying it. To claim, call the help line with the serial number. We pay the courier both ways.
5. Data. We are not responsible for lost files; please keep a copy of anything important.
6. Moving abroad. The guarantee is valid only in the country where the laptop was bought.""",
     "b": """Your Tessaro laptop: what our store covers

Nobody likes a broken laptop, so here is the short version.

Something went wrong? Phone us and have the serial number ready. A courier collects the laptop and brings it back, and neither trip costs you anything. We mend it at no cost to you. Should we fail to do so in 14 days, you get a new one that is at least as good. Any parts we take out, we keep.

For how long? Three years from the day on your till receipt. Batteries wear out, so those are covered for one year.

Register first: do it on our site no more than 60 days after you buy.

When can we not help? If it was dropped, got wet or was hit by lightning. If somebody we have not approved has been inside it. If it only looks scratched.

Going to live overseas? Your cover travels with you to any country in the European Union.

One more thing: we cannot get lost files back, so make backups. Students pay nothing for a yearly clean and check-up.""",
     "differs": [("length of cover", r"length|cover|guarantee|warranty|period|duration", r"24|two[- ]years?", r"three[- ]years?|\b36\b|3[- ]years?"),
                 ("repair time", r"repair|replace|mend", r"30", r"14"),
                 ("abroad", r"abroad|overseas|country|countries|territor|geograph|valid", r"country", r"European|EU\b")],
     "only_a": [], "only_b": [("student check-up", r"student|check-up|clean")]},

    {"id": "pool", "set": "tune", "a_name": "Harbour Pool Rules", "b_name": "Welcome Booklet",
     "a": """Harbour Swimming Club: Rules of Membership

Joining. Anyone aged 12 or over may join. New members pay a joining fee of 40 euros and a monthly subscription of 32 euros, collected by direct debit on the first of the month. Members under 16 need a parent's signature.

Opening hours. The pool opens at 6.30 in the morning on weekdays and at 8 at weekends. It closes at 9 in the evening every day. The pool is closed for cleaning in the first week of January.

In the water. A shower must be taken before swimming. Outdoor shoes may not be worn at the poolside. Diving is allowed only at the deep end. Children under 8 must be accompanied by an adult in the water; one adult may look after two children.

Guests. Each member may bring two guests a month at 6 euros a visit.

Leaving. Membership may be ended with one month's notice by e-mail. The joining fee is not returned. A member who breaks these rules may be suspended for up to three months by the committee.""",
     "b": """Welcome to Harbour! Everything a new swimmer wants to know

When can I swim? Monday to Friday we unlock the doors at half past six; on Saturday and Sunday you can lie in until eight. Last swimmers out by nine at night, all week long. We shut during the opening week of the year to scrub the tiles.

What will it cost? There is a one-off charge of 40 euros when you sign up. After that it is 35 euros a month, taken from your bank account on the 1st.

Who can be a member? You need to be at least ten years old. If you are not yet sixteen, mum or dad has to sign the form.

Bringing friends: up to four visits by friends every month, six euros each time.

Pool manners: rinse off first, leave street shoes in the changing room, and dive at the deep end only. Little ones who have not turned eight need a grown-up swimming beside them, and a grown-up can watch two of them at most.

Want to stop? Send us an e-mail a month ahead. We cannot give the sign-up charge back. If the rules are ignored the committee can keep you out for as long as three months. Lockers take a one-euro coin, which you get back.""",
     "differs": [("monthly price", r"month|subscription|fee|price|cost", r"32", r"35"),
                 ("minimum age", r"age|join|old|member", r"12|twelve", r"\bten\b|\b10\b"),
                 ("guests", r"guest|friend|visit", r"two|\b2\b", r"four|\b4\b")],
     "only_a": [], "only_b": [("locker coin", r"locker|coin")]},

    {"id": "supply", "set": "tune", "a_name": "Orchard Supply Terms", "b_name": "Meadow Supply Terms",
     "a": """Orchard Foods: Terms for Suppliers of Fresh Produce

Orders are sent by e-mail before noon and are delivered to our Leeds warehouse by 6 a.m. the next day. A delivery that arrives more than two hours late may be refused.

Fruit and vegetables must be at least class I and must be kept between 2 and 5 degrees during transport. Each crate carries a label with the farm, the harvest date and the batch number. We take samples from one crate in twenty.

We pay within 45 days of receiving a correct invoice. Prices are fixed for six months at a time. If we pay late, the supplier may charge interest of 2 percent a month.

The supplier keeps insurance of at least 1 million pounds and tells us within 24 hours of any food safety problem. Records are kept for five years.

Either side may end the arrangement with three months' written notice. Disputes go first to mediation in Leeds. The supplier may not use our name in advertising without permission.""",
     "b": """MEADOW GROCERS LTD
What we ask of growers who sell to us

Safety comes first. If anything could make a customer ill, we must hear about it inside a day. Hold on to your paperwork for five years, and carry cover of no less than five million pounds.

How a normal day runs. Our order reaches your inbox by midday; your lorry reaches our Leeds depot by six the following morning. Turn up over two hours behind time and we are entitled to send the load back.

The goods themselves. Class I or better. Between two and five degrees all the way. Every crate shows which farm it came from, when it was picked and which batch it belongs to. Our staff open one crate in ten to check.

Money. Invoices that are in order get settled in 30 days. We agree prices twice a year and they hold until the next round. Should we miss the date, you are free to add two percent for each month.

Going separate ways. Put it in writing three months ahead; that applies to both of us. If we fall out, we sit down with a mediator in Leeds before anything else. Please ask before you mention us in your adverts. Growers with organic certificates receive a premium of 8 percent.""",
     "differs": [("insurance", r"insur|cover", r"1 million|one million", r"5 million|five million"),
                 ("sampling", r"sampl|crate|check|inspect", r"twenty|\b20\b", r"\bten\b|\b10\b"),
                 ("payment time", r"pay|invoice|settle", r"45", r"30")],
     "only_a": [], "only_b": [("organic premium", r"organic|premium")]},

    {"id": "clinic", "set": "tune", "a_name": "Patient Instructions 2023", "b_name": "Patient Instructions 2026",
     "a": """Sample Clinic: Getting ready for your stomach scan (2023)

Do not eat anything for eight hours before the appointment. You may drink plain water until two hours before. Do not smoke on the day of the scan.

Bring your referral letter, a list of your medicines and the name of someone who can be reached by phone. Take your usual medicines with a sip of water, except tablets for diabetes, which you should leave until after the scan.

Tell the nurse if you are pregnant, if you are allergic to iodine, or if you have had an operation in the last six weeks.

The scan takes about 40 minutes. You lie on your back and are asked to hold your breath for a few seconds. It does not hurt. Someone else must drive you home, because the medicine we give you can make you drowsy for up to 12 hours.

Results are sent to your own doctor within ten working days. If you have strong pain or a fever after the scan, ring the ward at any hour. To change the appointment, ring at least 48 hours before.""",
     "b": """STOMACH SCAN: BEFORE, DURING AND AFTER (revised 2026)

AFTER
You may feel sleepy for as long as twelve hours, so do not drive: arrange a lift. Call the ward, day or night, should you develop a fever or severe pain. Your doctor will have the results in five working days.

BEFORE
* Nothing to eat in the last six hours. Water (and only water) is fine, but stop drinking it two hours before.
* No cigarettes that day.
* Swallow the medicines you normally take with a little water. The exception is diabetes tablets: take these once the scan is over.
* Let our nurse know about a pregnancy, an iodine allergy, or any surgery in the past six weeks.
* Pack the letter that referred you, a list of what medicines you take, and a phone contact.
* Cannot make it? Phone us two days ahead or more.
* Take off all jewellery and leave it at home.

DURING
Allow roughly forty minutes. Lying flat on your back, you will have to hold your breath for a couple of seconds now and then. There is no pain.""",
     "differs": [("fasting", r"eat|fast|food", r"eight|\b8\b", r"six|\b6\b"),
                 ("results", r"result", r"\bten\b|\b10\b", r"five|\b5\b")],
     "only_a": [], "only_b": [("jewellery", r"jewel")]},

    {"id": "survey", "set": "tune", "a_name": "City Transport Report", "b_name": "Residents Association Brief",
     "a": """City Transport Office: Cycling in Marlow, a report on the 2025 survey

In May 2025 we asked 1,200 residents how they travel. Of these, 31 percent said they cycle at least once a week, up from 22 percent in 2021. Among people under 30 the share was 47 percent.

The main reason for cycling was saving money, named by 58 percent of cyclists. Health came second. Among those who never cycle, fear of traffic was the most common reason, followed by having nowhere safe to leave a bike.

The city built 14 kilometres of separated lanes between 2021 and 2025 at a cost of 9 million euros. Cycling accidents that needed hospital treatment fell from 86 in 2021 to 61 in 2025.

We recommend building 10 more kilometres of lanes by 2028, lowering the speed limit to 30 kilometres an hour in the old town, and adding 600 parking stands at stations. The next survey takes place in 2027.""",
     "b": """Pedalling ahead? What the Marlow cycling figures mean for residents
A briefing by the Residents' Association

Let us start with what went well. Four years ago 86 cyclists ended up in hospital after a crash; this year it was 61. The fourteen kilometres of protected lanes laid since 2021 surely helped, though the bill of 12 million euros was steep.

Who rides? The transport office put its questions to twelve hundred of us in May. Nearly a third, 31 percent, get on a bike every week or more often; in 2021 it was 22 percent. With the under-30s it is close to half (47 percent).

Why do people ride, and why not? Cyclists mostly do it because it is cheap: 58 percent told the office so. Staying healthy was the runner-up. People who never ride say they are scared of cars, and then that there is no secure spot for a bicycle.

What should happen now? We back the plan for ten extra kilometres of lanes by 2028 and for six hundred stands at the stations. We do not support a limit of 30 in the old town; 40 would do. Shopkeepers on Bridge Street should be paid for trade they lost during the works. The office will ask us all again in 2027.""",
     "differs": [("lane cost", r"cost|million|bill|spen|euro", r"\b9\b|nine", r"12|twelve"),
                 ("old town speed", r"speed|limit|old town", r"30", r"40|not support|oppos")],
     "only_a": [], "only_b": [("compensate shopkeepers", r"shopkeep|Bridge Street|compensat")]},

    {"id": "trip", "set": "test", "a_name": "Letter to Parents", "b_name": "Teachers Plan",
     "a": """Westbrook School: letter to parents about the class trip to the coast

Dear parents, class 7 will spend three nights in Seahaven, leaving on Monday 4 May at 7.45 in the morning from the school gate. We expect to be back on Thursday 7 May at about 5 in the afternoon.

The trip costs 180 euros. This covers the coach, the hostel and all meals except lunch on the first day, so please send a packed lunch. Families who find the cost difficult may speak to Ms Alder in confidence. The money is due by 20 March.

Pupils should bring a waterproof jacket, a towel and sturdy shoes. They may bring up to 30 euros of pocket money. Phones are collected each night at nine and given back after breakfast.

Four teachers travel with the 48 pupils. Any child who needs medicine must hand it to Mr Rowe, labelled with the child's name. Lights go out at ten. If a pupil seriously breaks the rules, parents will be asked to come and collect them.""",
     "b": """SEAHAVEN, YEAR 7: STAFF PLAN

Who: forty-eight children, five of us. Rowe looks after medicines, which must carry the pupil's name.

When: coach waits at the gate on Monday 4 May, we roll at quarter to eight. Home again Thursday the 7th around five p.m.

Money: families pay 195 euros each and have until 20 March. Transport, beds and food are included, though not Monday's midday meal: the children bring their own sandwiches. Alder deals discreetly with anyone who struggles to pay.

Evenings: telephones in the box at nine, back to their owners once they have had breakfast. Beds and darkness at ten.

Kit to check on the coach: rain jacket, towel, strong footwear. Spending money is capped at twenty euros per child.

Trouble: in a serious case we ring home and the family fetches the pupil.

Wednesday: if it rains all day, we swap the cliff walk for the aquarium (booked, no charge to cancel).""",
     "differs": [("price", r"cost|price|pay|euro|fee", r"180", r"195"), ("teachers", r"teacher|staff|adult|supervis", r"four|\b4\b", r"five|\b5\b"),
                 ("pocket money", r"pocket|spending", r"30", r"twenty|\b20\b")],
     "only_a": [], "only_b": [("rain plan", r"rain|aquarium")]},

    {"id": "insurance", "set": "test", "a_name": "Policy Wording", "b_name": "Customer Summary",
     "a": """Kestrel Home Insurance: policy wording

1. Buildings. We pay up to 500,000 pounds to rebuild your home after fire, flood, storm or subsidence. You pay the first 250 pounds of each claim; for subsidence you pay the first 1,000 pounds.

2. Contents. Belongings are covered up to 60,000 pounds. No single item is covered for more than 1,500 pounds unless it is listed in your schedule. Bicycles are covered away from home up to 800 pounds if they were locked.

3. Not covered. We do not pay for wear and tear, for damage by pets, or for theft when the home has stood empty for more than 30 days in a row.

4. Claims. Tell us within 14 days of finding the damage. Report theft to the police and send us the crime number. We decide within 10 working days of having all the papers.

5. Cancelling. You may cancel within 14 days of the start and get all your money back. Afterwards we keep a fee of 35 pounds. We may cancel with seven days' notice if a payment is missed.

6. Legal help. We pay solicitors up to 50,000 pounds in a dispute with a neighbour.""",
     "b": """Your Kestrel cover at a glance

If the worst happens to the house
Fire, flood, a storm, the ground sinking: we put your home back up, spending as much as half a million pounds. Every claim starts with 250 pounds from you, or 1,000 if sinking ground was the cause.

Your things
In total, 60,000 pounds' worth. Anything worth over 2,000 pounds has to be named on your schedule, or that is the most you will get for it. A locked bike that is taken while you are out is covered to 800 pounds.

When we say no
* the dog chewed it
* it simply wore out
* burglars came while nobody had lived there for over 60 days running

How to claim
Let us know inside two weeks of noticing. For a burglary, phone the police first; we will need the number they give you. Once the paperwork is complete you will hear our decision in ten working days.

Changed your mind?
Full refund in the first fortnight. Later on it costs 35 pounds to leave. Miss a payment and we can end the cover after giving you a week's warning.

Emergency line
A plumber, electrician or locksmith will come out day or night, at no charge, up to three times a year.""",
     "differs": [("single item limit", r"item|worth|valuable|single|contents", r"1,?500", r"2,?000"),
                 ("empty home", r"empty|unoccupied|theft|burgl|vacant", r"30", r"60")],
     "only_a": [("legal help", r"legal|solicitor|dispute|neighbour")], "only_b": [("emergency call-out", r"emergency|plumber|locksmith|call-?out")]},

    {"id": "release", "set": "test", "a_name": "Engineering Plan", "b_name": "Sales Announcement",
     "a": """Lantern 5 release plan (engineering)

Scope. Lantern 5 adds offline mode, a dark theme and shared folders. Import from spreadsheets was planned but moves to version 5.1.

Dates. Feature work stops on 12 June. A test version goes to 200 volunteers on 19 June. General release is on 14 July, unless more than five serious faults are open a week before.

Support. Lantern 4 gets security fixes for another 18 months after the release. Lantern 3 is no longer supported.

Requirements. The desktop program needs at least 8 GB of memory and Windows 11 or macOS 14. The phone app works on Android 12 and later.

Moving over. Existing files open without conversion. Once a file is saved in the new format, Lantern 4 can no longer open it, so we warn users before the first save.

Team. The release manager is Ines Duarte. A daily meeting takes place at 9.15 during the last two weeks.""",
     "b": """Meet Lantern 5!

The wait ends on 14 July. Here is what your customers will love:

Work anywhere: no connection, no problem. Easy on the eyes: switch the whole program to dark. Better together: put your files in folders that colleagues can open too. And bring your spreadsheets straight in with the new importer, included from day one.

What do they need? A computer with 4 GB of memory or more, running Windows 11 or macOS 14. On the phone: Android 12 upwards.

Will old files work? Yes, they open as they are. Do tell people that a file saved by Lantern 5 is closed to Lantern 4 for good; the program itself gives a warning the first time.

Staying on Lantern 4? We keep it secure for a year and a half after launch. Anyone still using Lantern 3 should upgrade now: we have stopped looking after it.

Want to try it early? Two hundred customers get a preview on 19 June. Upgrading costs nothing for schools; everyone else pays 29 euros.""",
     "differs": [("spreadsheet import", r"spreadsheet|import", r"5\.1|later|moves|not|postpon|delay", r"includ|day one|importer|bring"),
                 ("memory", r"memory|RAM|GB|requirement", r"\b8\b", r"\b4\b")],
     # Added 12 Dec after the first test run: real points of the plan the key had left out (the target stays 0 invented).
     "only_a": [("feature freeze", r"feature work|12 June"), ("delay condition", r"serious fault|more than five"),
                ("release team", r"release manager|Ines|daily meeting")],
     "only_b": [("upgrade price", r"29|schools|price|cost|upgrad")]},
]


def long_pair(pairs: list[dict], name: str = "long") -> dict:
    """All of them as two long documents whose parts come in a different order: what a big file goes through."""
    b = pairs[1::2] + pairs[0::2]
    return {"id": name, "set": name, "a_name": "Collected Papers", "b_name": "Collected Guides",
            "a": "\n\n".join(p["a"] for p in pairs), "b": "\n\n".join(p["b"] for p in b),
            **{k: [x for p in pairs for x in p[k]] for k in ("differs", "only_a", "only_b")}}


# The held-out set, written 15 Dec 2026 before any run on it: other subjects, the same kinds of traps (a fact said two
# ways, "within an hour" against "59 minutes late"). Scores only: never tune compare with these in view. Joined into
# one long pair (long_held), it is the fair measure for big files, since the long pair above was tuned on.
HELD = [
    {"id": "gym", "set": "held", "a_name": "Ridgeway Gym Terms", "b_name": "Members Welcome Pack",
     "a": """Ridgeway Fitness: Terms of Membership

Fees. Standard membership costs 39 pounds a month, paid by direct debit on the first working day of each month. Students with a valid card pay 29 pounds. There is no joining fee.

Opening hours. The gym is open from 6 a.m. to 10 p.m. on weekdays and from 8 a.m. to 8 p.m. at weekends. It is closed on Christmas Day.

Classes. Members may book classes up to seven days ahead through the app. A member who misses a booked class without cancelling at least two hours before is barred from booking for 48 hours.

Guests. Each member may bring one guest a month free of charge. Guests must be 18 or over.

Freezing and leaving. Membership can be frozen for up to three months a year for illness or travel. To leave, give one month's notice in writing.

Lockers. Lockers are for use during a visit only; anything left overnight is removed.""",
     "b": """Welcome to Ridgeway!

When can I come? Weekdays we open the doors at six in the morning and lock up at eleven at night. On Saturdays and Sundays it's 8 till 8. We take one day off a year: 25 December.

What does it cost? 39 pounds every month, collected by direct debit at the start of the month. Show us a student card and you'll pay 25 pounds. Joining is free.

Booking classes: open the app and book as far as fourteen days in advance. If you can't make it, cancel at least two hours beforehand, otherwise you won't be able to book anything for the next two days.

Bringing a friend? You can bring two guests a month at no charge, as long as they are 18 or older.

Need a break? Pause your membership for up to three months each year if you are ill or away. Want to stop altogether? Let us know in writing one month ahead.

Personal trainers are available from 30 pounds a session.""",
     "differs": [("weekday closing", r"clos|lock|hour|open", r"10 ?p\.?m|ten", r"eleven|11"),
                 ("student price", r"student", r"29", r"25"),
                 ("booking window", r"book|advance|ahead", r"seven|\b7\b", r"fourteen|\b14\b"),
                 ("guests", r"guest|friend", r"one guest|\bone\b|\b1\b", r"two|\b2\b")],
     "only_a": [("lockers", r"locker")],
     "only_b": [("personal trainers", r"trainer|personal")]},

    {"id": "library", "set": "held", "a_name": "Library Lending Policy", "b_name": "Borrowing Made Easy",
     "a": """Westbrook Public Library: Lending Policy

Who may borrow. Anyone who lives, works or studies in Westbrook may join. Children under 12 need a parent's signature.

How many items. Adults may borrow up to 12 items at a time, of which no more than 4 may be DVDs.

Loan periods. Books are lent for three weeks and DVDs for one week. A loan may be renewed twice, online or by phone, unless another reader has reserved the item.

Late returns. Adult books incur a fine of 20 pence per day, up to a maximum of 5 pounds per item. Children's books are never fined.

Lost or damaged items. The borrower pays the replacement cost plus a 3 pound handling charge.

Reservations. Reserving an item costs 50 pence.""",
     "b": """Borrowing made easy at Westbrook Library

Can I join? Yes, if you live, work or study in Westbrook. Under-12s need a grown-up to sign their form.

How much can I take home? Up to 15 things at once, and up to 4 of them can be DVDs.

For how long? Keep books for three weeks and DVDs for two weeks. You can renew three times online or on the phone, unless someone else is waiting for the item.

What if I'm late? It's 20p a day for adult books, and we never charge more than 5 pounds for one item. Children's books are free of fines.

Lost something? You pay what it costs us to replace it, plus a handling charge of 3 pounds.

Our e-books and audiobooks can be borrowed from home through the library app.""",
     "differs": [("item limit", r"item|things|how many|at a time|at once|borrow up", r"12|twelve", r"15|fifteen"),
                 ("dvd loan", r"dvd", r"one week|1 week|seven days", r"two weeks|2 weeks|fourteen"),
                 ("renewals", r"renew", r"twice|two", r"three")],
     "only_a": [("reservation fee", r"reserv|50 ?p")],
     "only_b": [("e-books", r"e-?book|audio")]},

    {"id": "rental", "set": "held", "a_name": "Hire Agreement", "b_name": "Rental Quick Guide",
     "a": """Brightway Car Hire: Rental Agreement (extract)

Driver. The driver must be at least 23 years old and have held a full licence for two years.

Deposit. A deposit of 300 pounds is held on a credit card and released within ten days of return.

Fuel. The car is supplied with a full tank and must be returned full; otherwise refuelling is charged at 2.50 pounds per litre.

Mileage. Hires include 200 miles per day; each extra mile costs 25 pence.

Late return. A car returned more than 59 minutes late is charged an extra day.

Cover. Collision damage cover is included, with an excess of 1,000 pounds.

Breakdown. Call the 24-hour line on the key fob.""",
     "b": """Brightway Rental: the quick guide

Before you drive: you need to be 25 or older and to have had your full licence for at least two years.

Deposit: we hold 300 pounds on your credit card and let it go within ten days of you bringing the car back.

Fuel: you get the car full and bring it back full. If you don't, we fill it up for you at 2.50 pounds a litre.

Miles: you can drive unlimited miles.

Running late? Bring it back within an hour of the agreed time or we charge another full day.

Damage: collision cover comes with the car; you pay the first 1,000 pounds of any claim.

Extra drivers can be added for 8 pounds a day.""",
     "differs": [("minimum age", r"age|old|years old|driver", r"23", r"25"),
                 ("mileage", r"mile", r"200|25 ?p|limit", r"unlimited")],
     "only_a": [("breakdown line", r"breakdown|24-hour|key fob")],
     "only_b": [("extra drivers", r"extra driver|additional driver|8 pounds")]},

    {"id": "lease", "set": "held", "a_name": "Tenancy Agreement", "b_name": "Tenant Handbook",
     "a": """Elm Court Flats: Tenancy Agreement (main terms)

Rent. The rent is 950 pounds a month, due on the first day of each month by standing order.

Deposit. The tenant pays a deposit of five weeks' rent, held in a government-approved scheme.

Length. The tenancy runs for 12 months. After that it continues month to month.

Notice. The tenant may end the tenancy after the first 12 months by giving two months' notice.

Pets. No pets may be kept without the landlord's written consent.

Repairs. The landlord repairs the structure, heating and hot water. Urgent repairs are attended within 24 hours.

Decoration. The tenant may not paint or put up shelves without written consent.""",
     "b": """Elm Court: a handbook for tenants

Paying rent: 950 pounds a month, by standing order, on the 1st.

Your deposit: six weeks' rent, protected in a government scheme.

How long? Your first term is 12 months, then the tenancy rolls on month by month.

Moving out: after the first year, tell us one month before you go.

Pets: small caged animals are fine; anything else needs our written permission.

Repairs: we look after the building, the heating and the hot water, and we come out to urgent problems within 24 hours.

Bins are collected on Tuesdays.""",
     "differs": [("deposit", r"deposit", r"five|\b5\b", r"six|\b6\b"),
                 ("notice", r"notice|moving out|end the tenancy|leav", r"two months|2 months", r"one month|1 month"),
                 ("pets", r"pet|animal", r"no pets|consent|without", r"caged|small")],
     "only_a": [("decoration", r"decorat|paint|shel")],
     "only_b": [("bins", r"bin|rubbish|collect")]},

    {"id": "conference", "set": "held", "a_name": "Conference Registration Terms", "b_name": "Attendee FAQ",
     "a": """DataWorks 2027: Registration Terms

Dates and place. The conference runs from 9 to 11 March 2027 at the Riverside Centre, Leeds.

Prices. An early-bird ticket costs 450 pounds until 31 December 2026; after that the price is 550 pounds. Students pay 150 pounds.

Cancellation. Tickets cancelled before 1 February 2027 are refunded minus a 50 pound fee. No refunds after that date, but a ticket may be passed to a colleague.

Workshops. Each attendee may join two workshops. Places are limited to 30 per workshop.

Recordings. Talks are recorded and sent to attendees within two weeks.""",
     "b": """DataWorks 2027: your questions answered

When and where? 9 to 11 March 2027, Riverside Centre in Leeds.

How much? Book by 31 December 2026 and it's 450 pounds; from January it's 550. Student tickets are 175 pounds.

Can I cancel? Up to 1 February 2027 we refund you, keeping 50 pounds. After that we can't refund, but you can give your ticket to a colleague.

Workshops: pick up to three, with room for 30 people in each.

Will talks be recorded? Yes, and everyone who attended gets them within a month.

Lunch and coffee are included each day.""",
     "differs": [("student price", r"student", r"150", r"175"),
                 ("workshops", r"workshop", r"two|\b2\b", r"three|\b3\b"),
                 ("recordings", r"record", r"two weeks|2 weeks|fortnight", r"month")],
     "only_a": [],
     "only_b": [("lunch", r"lunch|coffee|food|catering")]},

    {"id": "itpolicy", "set": "held", "a_name": "IT Security Policy", "b_name": "Staff IT Tips",
     "a": """Halden Partners: IT Security Policy

Passwords. Passwords must be at least 12 characters long and are changed every 90 days. Two-factor sign-in is required for email and the client database.

Devices. Work may be done only on company laptops. Personal phones may be used for email if the company app is installed.

Locking. Screens lock automatically after 5 minutes without use.

Data. Client files may not be copied to USB drives. Files are kept on the shared drive, which is backed up every night.

Incidents. Suspected security incidents must be reported to the IT desk within one hour.

Training. All staff complete security training every year.""",
     "b": """IT tips for Halden staff

Passwords: make them 14 characters or longer. You'll be asked for a new one every 90 days. Email and the client database also ask for a code from your phone.

Your devices: use your company laptop for work. Email on your own phone is fine once you've installed our app.

Walking away? Your screen locks itself after 10 minutes.

Files: never put client files on a USB stick. Save to the shared drive; we back it up every night.

Something looks wrong? Tell the IT desk within an hour.

Wi-Fi for visitors is on the guest network only.""",
     "differs": [("password length", r"password|character", r"12|twelve", r"14|fourteen"),
                 ("screen lock", r"lock|screen", r"\b5\b|five", r"10|ten")],
     "only_a": [("training", r"training")],
     "only_b": [("guest wi-fi", r"wi-?fi|guest network|visitor")]},
]
